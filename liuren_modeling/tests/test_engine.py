from engine import Engine
from model import ModelConfig
from request import Request, RequestState
import time

model_config_kwargs = {"head_dim": 128, "num_heads": 64, "precision_bytes": 2, "num_layers": 64}
model_config = ModelConfig(num_dp_partitions=2, duration=0.3, **model_config_kwargs)

request = Request(num_input_tokens=10, num_output_tokens=50)

engine = Engine([1], 1, model_config)
request.state = RequestState.DECODING
request.num_current_need_computed_tokens = 1
engine.handle(request)
time.sleep(3)
print(request.num_decoded_tokens)
print(engine.batch_scheduler.kv_manager.stats())
# while True:
#     print(request.num_decoded_tokens)