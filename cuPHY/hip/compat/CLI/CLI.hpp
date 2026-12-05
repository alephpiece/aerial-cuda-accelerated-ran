#pragma once

// Small CLI11-compatible subset used by the standalone cuPHY examples.  The
// BW100 build does not ship CLI11, and these examples only need scalar/string
// options, repeated string vectors, flags, required options and callbacks.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <functional>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace CLI {

class ParseError : public std::runtime_error {
public:
    explicit ParseError(const std::string& message) : std::runtime_error(message) {}
    ParseError(std::initializer_list<std::string> messages)
        : std::runtime_error(messages.size() ? *std::prev(messages.end()) : "parse error") {}
};

class ValidationError : public ParseError {
public:
    explicit ValidationError(const std::string& message) : ParseError(message) {}
};

struct Validator {};
inline const Validator ExistingFile{};
inline const Validator PositiveNumber{};
inline const Validator NonNegativeNumber{};
template <typename T, typename U> inline Validator Range(T, U) { return {}; }
enum ignore_case_t { ignore_case };
inline Validator IsMember(std::initializer_list<const char*>, ignore_case_t = ignore_case) { return {}; }

namespace detail {
template <typename T>
void assign_value(T& dst, const std::string& text)
{
    if constexpr(std::is_same_v<T, std::string>) {
        dst = text;
    } else if constexpr(std::is_same_v<T, bool>) {
        std::string value = text;
        std::transform(value.begin(), value.end(), value.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if(value == "1" || value == "true" || value == "yes" || value == "on") dst = true;
        else if(value == "0" || value == "false" || value == "no" || value == "off") dst = false;
        else throw ParseError("invalid boolean value: " + text);
    } else if constexpr(std::is_integral_v<T>) {
        std::size_t pos = 0;
        if constexpr(std::is_signed_v<T>) dst = static_cast<T>(std::stoll(text, &pos, 0));
        else dst = static_cast<T>(std::stoull(text, &pos, 0));
        if(pos != text.size()) throw ParseError("invalid integer value: " + text);
    } else if constexpr(std::is_floating_point_v<T>) {
        std::size_t pos = 0;
        dst = static_cast<T>(std::stod(text, &pos));
        if(pos != text.size()) throw ParseError("invalid numeric value: " + text);
    }
}
} // namespace detail

class Option {
public:
    Option* required() { required_ = true; return this; }
    Option* capture_default_str() { return this; }
    template <typename T> Option* default_val(T&&) { return this; }
    Option* expected(int minimum, int maximum = 1)
    {
        min_values_ = minimum;
        max_values_ = maximum;
        return this;
    }
    template <typename T> Option* check(T&&) { return this; }
    Option* group(const std::string&) { return this; }
    template <typename F> Option* transform(F&& fn)
    {
        each_ = [fn = std::forward<F>(fn)](const std::string& value) { fn(value); };
        return this;
    }
    template <typename F> Option* each(F&& fn)
    {
        each_ = std::forward<F>(fn);
        return this;
    }
    std::size_t count() const { return seen_ ? 1u : 0u; }

private:
    friend class App;
    std::vector<std::string> names_;
    bool required_ = false;
    bool seen_ = false;
    bool vector_ = false;
    bool flag_ = false;
    int min_values_ = 1;
    int max_values_ = 1;
    std::function<void(const std::string&)> assign_;
    std::function<void()> flag_assign_;
    std::function<void(const std::string&)> each_;
};

class App {
public:
    explicit App(std::string description = {}) : description_(std::move(description))
    {
        options_.reserve(32);
    }

    App* add_option_group(const std::string&, const std::string& = {}) { return this; }

    Option* add_option(const std::string& names, const char*)
    {
        auto option = make_option(names);
        option->assign_ = [](const std::string&) {};
        return option;
    }

    template <typename T>
    Option* add_option(const std::string& names, T& value, const std::string& = {})
    {
        auto option = make_option(names);
        if constexpr(std::is_same_v<T, std::vector<std::string>>) {
            option->vector_ = true;
            option->max_values_ = -1;
            option->assign_ = [&value](const std::string& text) { value.push_back(text); };
        } else {
            option->assign_ = [&value](const std::string& text) { detail::assign_value(value, text); };
        }
        return option;
    }

    Option* add_flag(const std::string& names, bool& value, const std::string& = {})
    {
        auto option = make_option(names);
        option->flag_ = true;
        option->min_values_ = 0;
        option->max_values_ = 0;
        option->flag_assign_ = [&value]() { value = true; };
        return option;
    }

    void footer(const std::string&) {}
    void callback(std::function<void()> fn) { callback_ = std::move(fn); }

    void parse(int argc, char** argv)
    {
        for(int i = 1; i < argc;) {
            const std::string token(argv[i]);
            if(token == "-h" || token == "--help") {
                std::cout << description_ << '\n';
                throw ParseError("help requested");
            }
            auto found = aliases_.find(token);
            if(found == aliases_.end()) throw ParseError("unknown option: " + token);
            Option& option = *found->second;
            option.seen_ = true;
            ++counts_[token];
            ++i;
            if(option.flag_) {
                option.flag_assign_();
                continue;
            }
            int consumed = 0;
            while(i < argc && (option.vector_ || consumed == 0) &&
                  (argv[i][0] != '-' || looks_numeric(argv[i]))) {
                option.assign_(argv[i]);
                if(option.each_) option.each_(argv[i]);
                ++i;
                ++consumed;
                if(option.max_values_ > 0 && consumed >= option.max_values_) break;
            }
            if(consumed < option.min_values_)
                throw ParseError("missing value for option: " + token);
        }
        for(const auto& option : options_) {
            if(option.required_ && !option.seen_)
                throw ParseError("missing required option: " + option.names_.front());
        }
        if(callback_) callback_();
    }

    std::size_t count(const std::string& name) const
    {
        auto found = aliases_.find(name);
        return found != aliases_.end() && found->second->seen_ ? 1u : 0u;
    }

    int exit(const ParseError& error) const
    {
        if(std::string(error.what()) != "help requested")
            std::cerr << error.what() << '\n';
        return std::string(error.what()) == "help requested" ? 0 : 1;
    }

private:
    Option* make_option(const std::string& names)
    {
        options_.emplace_back();
        Option* option = &options_.back();
        std::stringstream stream(names);
        std::string name;
        while(std::getline(stream, name, ',')) {
            option->names_.push_back(name);
            aliases_[name] = option;
        }
        return option;
    }

    static bool looks_numeric(const char* value)
    {
        if(value[0] != '-') return false;
        return std::isdigit(static_cast<unsigned char>(value[1])) || value[1] == '.';
    }

    std::string description_;
    // The examples register all options before parsing, so reserving avoids
    // invalidating pointers held by the alias table.
    std::vector<Option> options_;
    std::unordered_map<std::string, Option*> aliases_;
    std::unordered_map<std::string, std::size_t> counts_;
    std::function<void()> callback_;
};

} // namespace CLI

#define CLI11_PARSE(app, argc, argv)          \
    try { (app).parse((argc), (argv)); }      \
    catch(const CLI::ParseError& e) { return (app).exit(e); }
