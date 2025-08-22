import json
import pandas as pd
import argparse
import os
import re
import sqlite3
import numpy as np
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Optional, Tuple, Dict
from collections import defaultdict

# 配置日志
logging.basicConfig(
    level=logging.INFO,  # 默认日志等级为info
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('data_transformation.log')
    ]
)
logger = logging.getLogger(__name__)

# 定义不需要读取解析的方法列表
SKIP_METHODS = [
    "vllm.entrypoints.openai.serving_completion.OpenAIServingCompletion.create_completion",
    "vllm.entrypoints.openai.serving_chat.OpenAIServingChat.create_chat_completion",
]

# 定义方法名映射规则
METHOD_MAPPING = {
    "vllm.entrypoints.openai.serving_chat.OpenAIServingChat.create_chat_completion": {
        "domain": "Request",
        "name": "createChatCompletion"
    },
    "vllm.entrypoints.openai.serving_completion.OpenAIServingCompletion.create_completion": {
        "domain": "Request",
        "name": "createCompletion"
    },
    "vllm.v1.engine.async_llm.AsyncLLM.generate": {
        "domain": "Request",
        "name": "asyncGenerate"
    },
    "vllm.v1.engine.async_llm.AsyncLLM.add_request": {
        "domain": "Request",
        "name": "httpReq"
    },
    "vllm.entrypoints.openai.serving_completion.OpenAIServingCompletion.request_output_to_completion_response": {
        "domain": "Request",
        "name": "httpRes"
    },
    "vllm.forward_context.set_forward_context": {
        "domain": "ModelExecute",
        "name": "forward"
    },
    "vllm.v1.core.kv_cache_manager.KVCacheManager.allocate_slots": {
        "domain": "KVCache",
        "name": "Allocate"
    },
    "vllm.v1.core.kv_cache_manager.KVCacheManager.free": {
        "domain": "KVCache",
        "name": "Free"
    },
    "vllm.v1.core.kv_cache_manager.KVCacheManager.get_computed_blocks": {
        "domain": "KVCache",
        "name": "GetCacheHitRate"
    },
    "vllm.v1.core.sched.scheduler.Scheduler.add_request": {
        "domain": "BatchSchedule",
        "name": "Enqueue"
    },
    "vllm.v1.core.sched.scheduler.Scheduler.schedule": {
        "domain": "BatchSchedule",
        "name": "batchFrameworkProcessing"
    },
    "vllm.v1.engine.core_client.AsyncMPClient._send_input_message": {
        "domain": "SendInputMessage",
        "name": "sendInputMessage"
    },
    "vllm.v1.engine.core.EngineCore.execute_model": {
        "domain": "ModelExecute",
        "name": "modelExec"
    },
    "vllm_ascend.worker.model_runner_v1.NPUModelRunner.execute_model": {
        "domain": "NPUExecute",
        "name": "npuModelExec"
    },
    "vllm_ascend.worker.model_runner_v1.NPUModelRunner._process_reqs": {
        "domain": "NPUExecute",
        "name": "npuReqsProc"
    },
    "vllm_ascend.worker.model_runner_v1.NPUModelRunner._make_attention_mask": {
        "domain": "NPUExecute",
        "name": "npuAttnMaskBuilder"
    },
    "vllm.v1.engine.core_client.AsyncMPClient.get_output_async": {
        "domain": "Request",
        "name": "getOutputAsync"
    },
    "vllm.v1.engine.output_processor.RequestOutputCollector.get": {
        "domain": "NPUExecute",
        "name": "outputSync"
    },
    "vllm.v1.metrics.stats.IterationStats.update_from_output": {
        "domain": "Output",
        "name": "recordIterationMetrics"
    },
    "vllm.v1.engine.output_processor.OutputProcessor.process_outputs": {
        "domain": "Request",
        "name": "processOutputs"
    },
    "vllm.v1.core.sched.scheduler.Scheduler._free_request": {
        "domain": "BatchSchedule",
        "name": "FINISHED+"  # 修改为FINISHED+
    }
}

# 定义消息字段重命名规则
MESSAGE_KEY_MAPPING = {
    "request_ids": "rid",
    "num_free_blocks": "deviceBlock=",
    "request_id": "rid",
    "total_num_scheduled_tokens": "batch_size",
    "free_request_id": "rid",
    "prompt_len": "recvTokenSize="
}

# 定义需要提取的字段及其重命名映射
COLUMN_MAPPING = {
    "method_identifier": "method",  # 保留原始方法名用于映射
    "start_ms": "timestamp",
    "end_ms": "endTimestamp",
    "thread_id": "tid",
    "trace_data_json": "message"
}

def extract_role_and_pid_from_filename(file_path: str) -> Tuple[Optional[str], Optional[int]]:
    """Extract role and PID from filename."""
    filename = os.path.basename(file_path)
    match = re.search(r'^([a-zA-Z0-9]+)_(\d+)\.json$', filename)
    if match:
        try:
            role = match.group(1).lower()
            pid = int(match.group(2))
            return role, pid
        except ValueError:
            pass
    return None, None

def find_json_files(directory: str) -> List[str]:
    """Find all JSON files in the given directory recursively."""
    json_files = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.lower().endswith('.json'):
                json_files.append(os.path.join(root, file))
    return json_files

def apply_method_mapping(original_method: str) -> Tuple[str, str]:
    """Apply method name mapping rules."""
    # 查找匹配的映射规则
    for pattern, mapping in METHOD_MAPPING.items():
        # 使用精确匹配而不是部分匹配
        if pattern == original_method:
            return mapping["domain"], mapping["name"]
    
    # 如果没有匹配规则，返回默认值
    return "UnknownDomain", original_method

def should_skip_method(method_identifier: str, parse_all: bool) -> bool:
    """
    Determine if a method should be skipped.
    :param method_identifier: method identifier
    :param parse_all: whether to parse all methods
    :return: True to skip, False to keep
    """
    if parse_all:
        return False  # Parse all methods, don't skip any
    return method_identifier in SKIP_METHODS

batch_rid_counter = defaultdict(int)
model_exec_rid = defaultdict(int)

def transform_message(message_str: str, domain: str, name: str, parse_all: bool) -> str:
    """Transform message field content and add domain information."""
    if not message_str or message_str == "{}":
        # If original message is empty, create a new message with domain
        return json.dumps({"domain": domain, "name": name})
    
    try:
        # Parse JSON string
        message_data = json.loads(message_str)
        
        # Special handling: remove request_ids field for npuModelExec and npuReqsProc when not using parse-all
        if (not parse_all and 
            (name == "npuModelExec" or name == "npuReqsProc") and 
            "request_ids" in message_data):
            del message_data["request_ids"]
        
        # Special handling: processOutputs method needs to be split into multiple records
        if name == "processOutputs" and "req_trace_info" in message_data:
            # Return original message, splitting logic will be handled in process_single_file
            message_data["domain"] = domain
            message_data["name"] = name
            return json.dumps(message_data)
        
        # Add domain information
        message_data["domain"] = domain
        # Add name information
        message_data["name"] = name
        
        # Special handling for FINISHED+ records
        if name == "FINISHED+":
            message_data["name"] = "ReqState"  # Change name to ReqState
            message_data["FINISHED+"] = 1  # Add FINISHED+ field
        
        # Apply key name mapping
        transformed_data = {}
        for key, value in message_data.items():
            # Apply mapping rules
            new_key = MESSAGE_KEY_MAPPING.get(key, key)
            transformed_data[new_key] = value

        def process_rid(rid_list, counter):
            trans_rid = []
            for rid in rid_list:
                iter_size = counter[rid]
                trans_rid.append({
                    "rid": rid,
                    "iter": iter_size
                })

                counter[rid] += 1
            return trans_rid
        
        if name == "batchFrameworkProcessing":
            if "rid" in transformed_data:
                rid_list = transformed_data["rid"]
                if isinstance(rid_list, list):
                    transformed_data["rid"] = process_rid(rid_list, batch_rid_counter)

        if name == "modelExec":
            if "rid" in transformed_data:
                rid_list = transformed_data["rid"]
                if isinstance(rid_list, list):
                    transformed_data["rid"] = process_rid(rid_list, model_exec_rid)
        
        # Serialize back to JSON string
        return json.dumps(transformed_data)
    except json.JSONDecodeError:
        # If parsing fails, create a new message with domain
        return json.dumps({"domain": domain, "name": name, "message": message_str})

def process_npu_model_exec_groups(records: List[Dict], pid: int) -> List[Dict]:
    """
    Group processing based on npuModelExec.
    Each group contains one npuModelExec, one npuReqsProc, and one forward.
    """
    new_records = []
    npu_model_exec_records = []
    npu_reqs_proc_records = []
    forward_records = []
    
    # Step 1: Classify records
    for record in records:
        try:
            message_data = json.loads(record.get('message', '{}'))
            name = message_data.get('name', '')
            
            if name == 'npuModelExec':
                npu_model_exec_records.append(record)
            elif name == 'npuReqsProc':
                npu_reqs_proc_records.append(record)
            elif name == 'forward':
                forward_records.append(record)
            else:
                new_records.append(record)  # Other records are kept directly
        except:
            new_records.append(record)  # Failed parsing also kept directly
    
    # Step 2: Group by time window (based on npuModelExec time range)
    for npu_model_exec in npu_model_exec_records:
        model_exec_start = npu_model_exec['timestamp']
        model_exec_end = npu_model_exec['endTimestamp']
        
        # Find npuReqsProc and forward within npuModelExec time range
        matching_npu_reqs_proc = None
        matching_forward = None
        
        # Find npuReqsProc
        for npu_reqs_proc in npu_reqs_proc_records:
            if (npu_reqs_proc['timestamp'] >= model_exec_start and 
                npu_reqs_proc['endTimestamp'] <= model_exec_end):
                matching_npu_reqs_proc = npu_reqs_proc
                break
        
        # Find forward
        for forward in forward_records:
            if (forward['timestamp'] >= model_exec_start and 
                forward['endTimestamp'] <= model_exec_end):
                matching_forward = forward
                break
        
        # If matching three records found, process them
        if matching_npu_reqs_proc and matching_forward:
            # ① Add preprocess record
            preprocess_record = create_preprocess_record(matching_npu_reqs_proc, matching_forward)
            new_records.append(preprocess_record)
            
            # ② Modify forward record's endTimestamp
            modified_forward = matching_forward.copy()
            modified_forward['endTimestamp'] = matching_npu_reqs_proc['endTimestamp']
            new_records.append(modified_forward)
            
            # ③ Add postprocess record
            postprocess_record = create_postprocess_record(matching_npu_reqs_proc, npu_model_exec)
            new_records.append(postprocess_record)
            
            # Add original npuModelExec and npuReqsProc records
            new_records.append(npu_model_exec)
            new_records.append(matching_npu_reqs_proc)
            
        else:
            # If no matching records found, add all records directly
            new_records.append(npu_model_exec)
            if matching_npu_reqs_proc:
                new_records.append(matching_npu_reqs_proc)
            if matching_forward:
                new_records.append(matching_forward)
    
    return new_records

def create_preprocess_record(npu_reqs_proc_record, forward_record):
    """Create preprocess record."""
    preprocess_record = npu_reqs_proc_record.copy()
    preprocess_record['message'] = json.dumps({
        "domain": "ModelExecute",
        "name": "preprocess"
    })
    preprocess_record['timestamp'] = npu_reqs_proc_record['timestamp']
    preprocess_record['endTimestamp'] = forward_record['timestamp'] - 1000  # Start time of forward
    return preprocess_record

def create_postprocess_record(npu_reqs_proc_record, npu_model_exec_record):
    """Create postprocess record."""
    postprocess_record = npu_model_exec_record.copy()
    postprocess_record['message'] = json.dumps({
        "domain": "ModelExecute",
        "name": "postprocess"
    })
    postprocess_record['timestamp'] = npu_reqs_proc_record['endTimestamp'] + 1000  # End time of npuReqsProc
    postprocess_record['endTimestamp'] = npu_model_exec_record['endTimestamp']  # End time of npuModelExec
    return postprocess_record

def process_single_file(file_path: str, role: str, pid: int, parse_all: bool = False) -> List[Dict]:
    """Process a single JSON file and extract records."""
    records = []
    skipped_count = 0
    try:
        with open(file_path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    raw_data = json.loads(line)
                    
                    # Check if method should be skipped
                    method_identifier = raw_data.get('method_identifier', '')
                    if should_skip_method(method_identifier, parse_all):
                        skipped_count += 1
                        continue
                    
                    record = {}
                    
                    # Add role and PID
                    record['role'] = role
                    record['pid'] = pid
                    
                    # Extract and rename required fields
                    for orig_key, new_key in COLUMN_MAPPING.items():
                        if orig_key in raw_data:
                            # Special handling for time fields
                            if orig_key in ['start_ms', 'end_ms']:
                                # Multiply by 1000 and keep as float
                                record[new_key] = raw_data[orig_key] * 1000.0
                            else:
                                record[new_key] = raw_data[orig_key]
                    
                    # Ensure method exists
                    if 'method' in record:
                        # Apply method name mapping
                        domain, new_method_name = apply_method_mapping(record['method'])
                        
                        # Debug日志：打印方法名映射关系
                        logger.debug(f"Method mapping: {record['method']} -> {new_method_name} -> {domain}")
                        logger.debug(f"File: {file_path}, Role: {role}, PID: {pid}")
                        
                        # Transform message field and add domain information
                        if 'message' in record:
                            record['message'] = transform_message(
                                record['message'],
                                domain,
                                new_method_name,
                                parse_all
                            )
                        else:
                            # If message field doesn't exist, create a new message with domain
                            record['message'] = json.dumps({"domain": domain, "name": new_method_name})
                    else:
                        # If original method name doesn't exist, set default method name
                        record['method'] = "UnknownMethod"
                        # Create default message with domain
                        record['message'] = json.dumps({"domain": "UnknownDomain", "name": "UnknownName"})
                    
                    # Special handling: split processOutputs records
                    if (new_method_name == "processOutputs" and 
                        'message' in record and 
                        record['message']):
                        try:
                            message_data = json.loads(record['message'])
                            if 'req_trace_info' in message_data:
                                # Create separate records for each request ID
                                for req_id, req_info in message_data['req_trace_info'].items():
                                    new_record = record.copy()
                                    new_record['message'] = json.dumps({
                                        "rid": req_id,
                                        "recvTokenSize=": req_info.get("prompt_len", 0),
                                        "domain": "Request",
                                        "name": "httpRes"
                                    })
                                    records.append(new_record)
                                continue  # Skip original record
                        except json.JSONDecodeError:
                            pass  # If parsing fails, keep original record
                    
                    records.append(record)
                except json.JSONDecodeError as e:
                    logger.error(f"JSON parsing error: {e}, File: {file_path}, Line: {line_num}")
                except Exception as e:
                    logger.error(f"Record processing error: {e}, File: {file_path}, Line: {line_num}")
        
        if skipped_count > 0:
            logger.debug(f"File {file_path} skipped {skipped_count} records")

    except IOError as e:
        logger.error(f"Cannot read file {file_path}: {e}")
    
    # Process npuModelExec groups
    if records:
        records = process_npu_model_exec_groups(records, pid)
    
    return records

def process_files(file_paths: List[str], db_path: str = None, parse_all: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Process multiple files and return DataFrames with results."""
    if not file_paths:
        return pd.DataFrame(), pd.DataFrame()
    
    main_records = []
    meta_records = []
    files_without_role_pid = []
    
    for file_path in file_paths:
        role, pid = extract_role_and_pid_from_filename(file_path)
        
        # Create metadata record
        meta_records.append({
            'file_path': file_path,
            'role': role,
            'pid': pid
        })
        
        if role is None or pid is None:
            files_without_role_pid.append(file_path)
            continue
        
        # Process file and collect records
        file_records = process_single_file(file_path, role, pid, parse_all)
        if file_records:
            main_records.extend(file_records)
    
    # Create DataFrames
    main_df = pd.DataFrame(main_records) if main_records else pd.DataFrame()
    meta_df = pd.DataFrame(meta_records) if meta_records else pd.DataFrame()
    
    # Add timestamp sorting and markId column
    if not main_df.empty:
        # Determine which timestamp column to use for sorting
        time_col = None
        if 'timestamp' in main_df.columns:
            time_col = 'timestamp'
        elif 'endTimestamp' in main_df.columns:
            time_col = 'endTimestamp'
        
        # Sort by timestamp
        if time_col:
            main_df = main_df.sort_values(by=time_col)
            logger.debug(f"Sorted by {time_col}")
        else:
            logger.warning("No timestamp column found, using original order")
        
        # Add continuously increasing markId
        main_df = main_df.reset_index(drop=True)
        main_df['markId'] = main_df.index
        logger.debug(f"Added markId column (0 to {len(main_df)-1})")
        
    # Save results to SQLite database
    if db_path and not main_df.empty:
        try:
            # Ensure directory exists
            db_dir = os.path.dirname(db_path) or '.'
            os.makedirs(db_dir, exist_ok=True)
            os.chmod(db_dir, 0o750)
            
            # Connect to SQLite database
            conn = sqlite3.connect(db_path)
            
            # Save main data to Mstx table
            main_df.to_sql('Mstx', conn, if_exists='replace', index=False)
            
            # Save metadata to Meta table
            meta_df['name'] = "hostname"
            meta_df['value'] = "vllm"
            meta_df.to_sql('Meta', conn, if_exists='replace', index=False)
            
            # Add additional record
            cursor = conn.cursor()
            cursor.execute("INSERT INTO Meta (name, value) VALUES (?, ?)", ('hostname', 'vllm'))
            conn.commit()
            logger.debug("Added extra record: name='hostname', value='vllm'")
            
            conn.close()
            logger.info(f"Database saved to: {db_path}")
            logger.debug(f"  - Mstx table records: {len(main_df)}")
            logger.debug(f"  - Meta table records: {len(meta_df) + 1}")

            os.chmod(db_path, 0o750)
        except Exception as e:
            logger.error(f"Error saving database: {e}")
    
    # Report unprocessed files
    if files_without_role_pid:
        logger.warning(f"Files without role/PID extraction, not processed: {len(files_without_role_pid)}")
        for file in files_without_role_pid:
            logger.debug(f"  - {file}")
    
    return main_df, meta_df

def generate_db_filename(output_dir: str = '.') -> str:
    """Generate database filename in the specified output directory."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    db_name = f"ms_service_{timestamp}.db"
    return os.path.join(output_dir, db_name)

def main():
    parser = argparse.ArgumentParser(
        description='Process JSON files efficiently, extract specific fields and apply method name mapping, results saved to SQLite database',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        'input_dir',
        help='Input directory path, will recursively find all .json files'
    )
    
    parser.add_argument(
        '-o', '--output',
        help='Output directory path for storing database files (optional), if not specified, current directory will be used',
        default='.'
    )
    
    parser.add_argument(
        '--parse-all',
        action='store_true',
        help='Parse all methods, including those skipped by default'
    )
    
    parser.add_argument(
        '--level', '-l',
        choices=['debug', 'info', 'warning', 'error', 'critical'],
        default='info',  # 默认为info
        help='Set logging level (debug, info, warning, error, critical)'
    )
    
    args = parser.parse_args()
    
    # Set logging level based on verbosity
    log_level = getattr(logging, args.level.upper())
    logger.setLevel(log_level)
    
    # Check input directory
    if not os.path.isdir(args.input_dir):
        logger.error(f"Input directory does not exist: {args.input_dir}")
        return
    
    # Check output directory
    if not os.path.isdir(args.output):
        logger.info(f"Creating output directory: {args.output}")
        os.makedirs(args.output, exist_ok=True)
    
    # Find JSON files
    file_paths = find_json_files(args.input_dir)
    if not file_paths:
        logger.error(f"No .json files found in directory: {args.input_dir}")
        return
    
    logger.info(f"Found {len(file_paths)} JSON files")
    if args.parse_all:
        logger.info("Mode: Parse all methods (including those skipped by default)")
    else:
        logger.debug(f"Mode: Skip {len(SKIP_METHODS)} configured methods")
    
    # Generate database file path in the output directory
    db_path = generate_db_filename(args.output)
    logger.info(f"Using database path: {db_path}")
    
    # Process files
    main_df, meta_df = process_files(file_paths, db_path, args.parse_all)
    
    # Print summary - 大部分为debug级别，只保留关键信息在info级别
    logger.info("Processing completed.")
    
    if not main_df.empty:
        logger.debug(f"- Main data records: {len(main_df)}")
        logger.debug(f"- Main data columns: {len(main_df.columns)}")
        
        # Display timestamp range
        if 'timestamp' in main_df.columns:
            min_start = main_df['timestamp'].min()
            max_start = main_df['timestamp'].max()
            logger.debug(f"- Start time range: {min_start:.2f} to {max_start:.2f}")
        
        if 'endTimestamp' in main_df.columns:
            min_end = main_df['endTimestamp'].min()
            max_end = main_df['endTimestamp'].max()
            logger.debug(f"- End time range: {min_end:.2f} to {max_end:.2f}")
        
        # Display method distribution
        if 'method' in main_df.columns:
            method_counts = main_df['method'].value_counts()
            logger.debug("Method distribution:")
            for method, count in method_counts.items():
                logger.debug(f"  {method}: {count}")
        
        # Display role distribution
        if 'role' in main_df.columns:
            role_counts = main_df['role'].value_counts()
            logger.debug("Role distribution:")
            for role, count in role_counts.items():
                logger.debug(f"  {role}: {count}")
        
        # Display PID distribution
        if 'pid' in main_df.columns:
            pid_counts = main_df['pid'].value_counts()
            logger.debug("PID distribution:")
            for pid, count in pid_counts.items():
                logger.debug(f"  {pid}: {count}")
        
        # Display sample records
        logger.debug("Sample records (first 3):")
        if 'message' in main_df.columns and 'markId' in main_df.columns:
            sample_df = main_df.head(3).copy()
            for _, row in sample_df.iterrows():
                logger.debug(f"  markId={row['markId']}, role={row['role']}, pid={row['pid']}, "
                           f"method={row['method']}, timestamp={row['timestamp']}, "
                           f"endTimestamp={row['endTimestamp']}, message={row['message'][:100]}...")
    else:
        logger.warning("- No valid main data loaded")
    
    if not meta_df.empty:
        logger.debug(f"- Metadata records: {len(meta_df)}")
        missing_info = meta_df[(meta_df['role'].isna()) | (meta_df['pid'].isna())]
        if not missing_info.empty:
            logger.warning(f"- Files without role/PID extraction: {len(missing_info)}")
    else:
        logger.warning("- No metadata generated")

if __name__ == '__main__':
    main()