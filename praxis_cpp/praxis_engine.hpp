#pragma once

#ifdef _WIN32
#define PRAXIS_API extern "C" __declspec(dllexport)
#else
#define PRAXIS_API extern "C"
#endif

// Extract the first balanced JSON object inside <tool_call>...</tool_call> (or bare {"name":...}).
// Returns the number of bytes written to out_buf (excluding null terminator), or 0 if none found,
// or -1 if out_buf is too small.
PRAXIS_API int praxis_extract_tool_call(const char* text, char* out_buf, int out_cap);

// Fast token estimator matching Praxis Python heuristic (~chars/4 + 6 per turn).
PRAXIS_API int praxis_estimate_turn_tokens(const char* content, int byte_len);

// Validate whether a JSON string has balanced braces/strings and contains "name".
PRAXIS_API int praxis_validate_tool_json(const char* json_str);
