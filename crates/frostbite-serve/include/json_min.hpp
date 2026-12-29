#pragma once
// Minimal strict JSON parser & serializer rejecting NaN/Inf/invalid UTF-8.
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "frostbite_core.hpp"

namespace frostbite {

struct JsonValue {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool bool_val = false;
    double num_val = 0.0;
    std::string str_val;
    std::vector<JsonValue> arr_val;
    std::map<std::string, JsonValue> obj_val;

    bool is_null() const { return type == Null; }
    bool is_obj() const { return type == Object; }
    bool is_arr() const { return type == Array; }
    bool is_str() const { return type == String; }
    bool is_num() const { return type == Number; }

    std::string get_str(const std::string& k, const std::string& def = "") const {
        if (type != Object) return def;
        auto it = obj_val.find(k);
        return (it != obj_val.end() && it->second.type == String) ? it->second.str_val : def;
    }
    int64_t get_i64(const std::string& k, int64_t def = 0) const {
        if (type != Object) return def;
        auto it = obj_val.find(k);
        return (it != obj_val.end() && it->second.type == Number) ? static_cast<int64_t>(it->second.num_val) : def;
    }
    double get_f64(const std::string& k, double def = 0.0) const {
        if (type != Object) return def;
        auto it = obj_val.find(k);
        return (it != obj_val.end() && it->second.type == Number) ? it->second.num_val : def;
    }
};

class JsonParser {
public:
    static bool parse(const std::string& src, JsonValue& out, std::string& err) {
        if (!is_valid_utf8(src)) {
            err = "invalid UTF-8 or NUL byte";
            return false;
        }
        JsonParser p(src);
        if (!p.parse_value(out, err, 0)) return false;
        p.skip_ws();
        if (p.pos_ != src.size()) {
            err = "trailing bytes";
            return false;
        }
        return true;
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    explicit JsonParser(const std::string& s) : s_(s) {}

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    bool parse_value(JsonValue& out, std::string& err, int depth) {
        if (depth > 32) { err = "nesting too deep"; return false; }
        skip_ws();
        if (pos_ >= s_.size()) { err = "unexpected EOF"; return false; }
        char c = s_[pos_];
        if (c == '{') return parse_obj(out, err, depth + 1);
        if (c == '[') return parse_arr(out, err, depth + 1);
        if (c == '"') { out = JsonValue{}; out.type = JsonValue::String; return parse_str(out.str_val, err); }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0) { pos_ += 4; out = JsonValue{}; out.type = JsonValue::Bool; out.bool_val = true; return true; }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) { pos_ += 5; out = JsonValue{}; out.type = JsonValue::Bool; out.bool_val = false; return true; }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0) { pos_ += 4; out = JsonValue{}; out.type = JsonValue::Null; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_num(out, err);
        err = "invalid token or NaN/Inf literal";
        return false;
    }

    bool parse_num(JsonValue& out, std::string& err) {
        size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            err = "invalid number";
            return false;
        }
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                err = "invalid fraction";
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                err = "invalid exponent";
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        std::string sub = s_.substr(start, pos_ - start);
        char* endp = nullptr;
        double v = std::strtod(sub.c_str(), &endp);
        if (!std::isfinite(v)) {
            err = "non-finite number (Inf/NaN)";
            return false;
        }
        out = JsonValue{};
        out.type = JsonValue::Number;
        out.num_val = v;
        return true;
    }

    bool parse_str(std::string& out, std::string& err) {
        ++pos_; // skip '"'
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20) { err = "unescaped control char"; return false; }
            if (c == '\\') {
                if (pos_ >= s_.size()) { err = "unterminated escape"; return false; }
                char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) { err = "bad unicode escape"; return false; }
                        unsigned int cp = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                            else { err = "bad hex"; return false; }
                        }
                        if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 6 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            unsigned int lo = 0;
                            bool lo_ok = true;
                            for (int k = 0; k < 4; ++k) {
                                char h = s_[pos_ + 2 + k];
                                lo <<= 4;
                                if (h >= '0' && h <= '9') lo |= (h - '0');
                                else if (h >= 'a' && h <= 'f') lo |= (h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') lo |= (h - 'A' + 10);
                                else { lo_ok = false; break; }
                            }
                            if (lo_ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                pos_ += 6;
                            }
                        }
                        if (cp == 0 || (cp >= 0xD800 && cp <= 0xDFFF)) { err = "invalid codepoint"; return false; }
                        if (cp < 0x80) out.push_back(static_cast<char>(cp));
                        else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else if (cp < 0x10000) {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: err = "invalid escape"; return false;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated string";
        return false;
    }

    bool parse_arr(JsonValue& out, std::string& err, int depth) {
        ++pos_;
        out = JsonValue{};
        out.type = JsonValue::Array;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
        while (true) {
            JsonValue elem;
            if (!parse_value(elem, err, depth)) return false;
            out.arr_val.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= s_.size()) { err = "unterminated array"; return false; }
            if (s_[pos_] == ']') { ++pos_; return true; }
            if (s_[pos_] != ',') { err = "expected comma in array"; return false; }
            ++pos_;
        }
    }

    bool parse_obj(JsonValue& out, std::string& err, int depth) {
        ++pos_;
        out = JsonValue{};
        out.type = JsonValue::Object;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
        while (true) {
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != '"') { err = "expected string key"; return false; }
            std::string key;
            if (!parse_str(key, err)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') { err = "expected colon"; return false; }
            ++pos_;
            JsonValue val;
            if (!parse_value(val, err, depth)) return false;
            out.obj_val[std::move(key)] = std::move(val);
            skip_ws();
            if (pos_ >= s_.size()) { err = "unterminated object"; return false; }
            if (s_[pos_] == '}') { ++pos_; return true; }
            if (s_[pos_] != ',') { err = "expected comma in object"; return false; }
            ++pos_;
        }
    }
};

inline std::string json_escape(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) continue;
        else out.push_back(static_cast<char>(c));
    }
    out.push_back('"');
    return out;
}

} // namespace frostbite
