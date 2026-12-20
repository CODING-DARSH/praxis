#include "praxis_engine.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <string>
#include <string_view>

namespace {

// Find a balanced JSON object starting at `start` (must point to '{').
// Returns end index (one past '}') or std::string_view::npos if unbalanced.
size_t find_balanced_json_end(std::string_view sv, size_t start) {
    if (start >= sv.size() || sv[start] != '{') {
        return std::string_view::npos;
    }
    int depth = 0;
    bool in_string = false;
    bool escaped = false;
    for (size_t i = start; i < sv.size(); ++i) {
        char c = sv[i];
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
        } else if (c == '{') {
            ++depth;
        } else if (c == '}') {
            --depth;
            if (depth == 0) {
                return i + 1;
            }
        }
    }
    return std::string_view::npos;
}

bool contains_name_key(std::string_view obj) {
    return obj.find("\"name\"") != std::string_view::npos;
}

int write_result(std::string_view slice, char* out_buf, int out_cap) {
    if (!out_buf || out_cap <= 0) {
        return -1;
    }
    int needed = static_cast<int>(slice.size());
    if (needed >= out_cap) {
        return -1;
    }
    std::memcpy(out_buf, slice.data(), slice.size());
    out_buf[needed] = '\0';
    return needed;
}

}  // namespace

PRAXIS_API int praxis_extract_tool_call(const char* text, char* out_buf, int out_cap) {
    if (!text) {
        return 0;
    }
    std::string_view sv(text);

    // 1. Prefer explicit <tool_call>...</tool_call> wrapper
    constexpr std::string_view kOpen = "<tool_call>";
    constexpr std::string_view kClose = "</tool_call>";
    size_t open_pos = sv.find(kOpen);
    if (open_pos != std::string_view::npos) {
        size_t search_from = open_pos + kOpen.size();
        size_t close_pos = sv.find(kClose, search_from);
        std::string_view inner = (close_pos != std::string_view::npos)
                                     ? sv.substr(search_from, close_pos - search_from)
                                     : sv.substr(search_from);
        size_t brace = inner.find('{');
        if (brace != std::string_view::npos) {
            size_t end = find_balanced_json_end(inner, brace);
            if (end != std::string_view::npos) {
                std::string_view obj = inner.substr(brace, end - brace);
                if (contains_name_key(obj)) {
                    return write_result(obj, out_buf, out_cap);
                }
            }
        }
    }

    // 2. Fallback: scan for first bare {"name": ...} JSON object
    size_t idx = 0;
    while (idx < sv.size()) {
        size_t brace = sv.find('{', idx);
        if (brace == std::string_view::npos) {
            break;
        }
        size_t end = find_balanced_json_end(sv, brace);
        if (end == std::string_view::npos) {
            break;
        }
        std::string_view obj = sv.substr(brace, end - brace);
        if (contains_name_key(obj)) {
            return write_result(obj, out_buf, out_cap);
        }
        idx = end;
    }
    return 0;
}

PRAXIS_API int praxis_estimate_turn_tokens(const char* content, int byte_len) {
    if (!content || byte_len <= 0) {
        return 7;  // max(1, 0) + 6
    }
    int est = byte_len / 4;
    return (est > 1 ? est : 1) + 6;
}

PRAXIS_API int praxis_validate_tool_json(const char* json_str) {
    if (!json_str) {
        return 0;
    }
    std::string_view sv(json_str);
    size_t first = 0;
    while (first < sv.size() && std::isspace(static_cast<unsigned char>(sv[first]))) {
        ++first;
    }
    size_t end = find_balanced_json_end(sv, first);
    if (end == std::string_view::npos) {
        return 0;
    }
    std::string_view obj = sv.substr(first, end - first);
    return contains_name_key(obj) ? 1 : 0;
}
