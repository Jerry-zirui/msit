#include <cstring>
#include <memory>
#include <iostream>
#include <algorithm>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include "ge/ge_ir_build.h"
#include "ge/ge_api_error_codes.h"

bool is_same_owner(const std::string& path) {
    struct stat file_stat;
    if (stat(path.c_str(), &file_stat) != 0) {
        std::cerr << "Error: cannot stat file " << path << std::endl;
        return false;
    }
    return file_stat.st_uid == getuid();
}

bool is_group_and_others_writable(const std::string& path) {
    struct stat file_stat;
    if (stat(path.c_str(), &file_stat) != 0) {
        std::cerr << "Error: cannot stat file " << path << std::endl;
        return false;
    }
    return (file_stat.st_mode & S_IWGRP) || (file_stat.st_mode & S_IWOTH);
}

bool is_parent_dir_has_right_permission(const std::string& path) {
    if (!is_same_owner(path) || is_group_and_others_writable(path)) {
        return false;
    }
    return true;
}

std::string File::GetFullPath(const std::string &originPath)
{
    if (originPath.empty()) {
        return "";
    }
    if (originPath[0] == PATH_SEPARATOR) {
        return originPath;
    }

    std::string cwd = nullptr;
    std::string cwdBuf = nullptr;
    try {
        cwdBuf = new char[PATH_MAX];
    } catch (const std::bad_alloc& e) {
        ERROR_LOG("create buffer failed: %s", e.what());
        throw std::runtime_error("No memory.");
    }
    cwd = getcwd(cwdBuf, PATH_MAX);
    if (cwd == nullptr) {
        delete[] cwdBuf;
        return "";
    }

    std::string fullPath = std::move(std::string(cwd) + PATH_SEPARATOR + originPath);
    delete[] cwdBuf;
    cwdBuf = nullptr;

    return fullPath;
}

static std::vector<std::string> SplitPath(const std::string &path)
{
    std::vector<std::string> tokens;
    size_t len = path.length();
    size_t start = 0;

    while (start < len) {
        size_t end = path.find(PATH_SEPARATOR, start);
        if (end == std::string::npos) {
            end = len;
        }
        if (start != end) {
            tokens.push_back(path.substr(start, end - start));
        }
        start = end + 1;
    }
    return tokens;
}

std::string File::GetAbsPath(const std::string &originPath)
{
    std::string fullPath = GetFullPath(originPath);
    if (fullPath.empty()) {
        return "";
    }

    std::vector<std::string> tokens = SplitPath(fullPath);
    std::vector<std::string> tokensRefined;

    for (std::string& token : tokens) {
        if (token.empty() || token == ".") {
            continue;
        } else if (token == "..") {
            if (tokensRefined.empty()) {
                return "";
            }
            tokensRefined.pop_back();
        } else {
            tokensRefined.emplace_back(token);
        }
    }

    if (tokensRefined.empty()) {
        return "/";
    }
    std::string resolvedPath("");
    for (std::string& token : tokensRefined) {
        resolvedPath.append("/").append(token);
    }
    return resolvedPath;
}
std::string File::GetParentDir(const std::string& path)
{
    size_t found = path.find_last_of('/');
    if (found != std::string::npos) {
        return path.substr(0, found);
    }
    return ".";
}

    

bool SaveOM(const void *model, size_t length, const std::string &file_path)
{
    if (length <= 0 || model == nullptr) {
        return false;
    }

    uint8_t* om_buffer = nullptr;
    try {
        om_buffer = new uint8_t[length];
    } catch (const std::bad_alloc& e) {
        std::cerr << "Memory allocation failed: " << e.what() << std::endl;
        return false;
    }

    // 没有结束迭代器的话，使用copy_n更加规范
    std::copy_n(static_cast<const uint8_t*>(model), length, om_buffer);

    ge::ModelBufferData om_model;
    // std::shared_ptr默认使用delete来释放内存，会导致对new[]的ub行为。所以自定义为delete[]
    om_model.data = std::shared_ptr<uint8_t>(om_buffer, [](uint8_t* p) {delete[] p;});
    om_model.length = length;
    
    praent_file_path = GetParentDir(GetFullPath(file_path));
    if(!is_parent_dir_has_right_permission(praent_file_path)){
        std << "path permission should not be over 0o750(rwxr-x---)";
        return false;
    }
    auto ret = ge::aclgrphSaveModel(file_path.c_str(), om_model);
    if (ret != ge::SUCCESS) {
        return false;
    }
    return true;
}