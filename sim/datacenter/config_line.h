// -*- c-basic-offset: 4; indent-tabs-mode: nil -*-
#ifndef CONFIG_LINE_H
#define CONFIG_LINE_H
#include <cstdio>
#include <cstring>
#include <istream>
#include <limits>
#include <stdexcept>
#include <string>
// The lines of a fabric config file, read one setting at a time. A line's fields are separated by
// single spaces, and a reader uses the first two, a key and its value. Of a line, only as much of
// the first field as the longest key asked about and a text or decimal-fraction value of a key the
// reader knows are kept; an unsigned value is computed as it is read, and the rest is read past, so
// a comment, an unused field or an unsigned value of any length costs no memory.
class ConfigLines {
  public:
    explicit ConfigLines(std::istream& in) : _in(in) {}
    // Moves to the next line that states a setting, or returns false at the end of the input.
    // An empty line, a line that starts with a space and a comment state no setting.
    bool next_setting() {
        if (_line_open) skip_line();
        for (int c = _in.peek(); c != EOF; c = _in.peek()) {
            if (c != '\n' && c != ' ' && c != '#') {
                _key.clear();
                _after_key = 0;
                _line_open = true;
                return true;
            }
            skip_line();
        }
        return false;
    }
    bool key_is(const char* key) {
        const size_t length = std::strlen(key);
        while (_after_key == 0 && _key.size() <= length) {
            const int c = _in.get();
            if (c == ' ' || c == '\n' || c == EOF) {
                _after_key = c;
                _line_open = c == ' ';
            } else {
                _key.push_back((char)c);
            }
        }
        return _after_key != 0 && _key == key;
    }
    // The field after the key, up to the next space. Called once, after `key_is` matched.
    std::string value() {
        require_value();
        std::string field;
        for (int c = _in.peek(); c != ' ' && c != '\n' && c != EOF; c = _in.peek()) {
            field.push_back((char)_in.get());
        }
        return field;
    }
    // `std::stoul` of the field after the key, computed as the field is read: C-locale white space,
    // an optional sign and decimal digits, negated in unsigned arithmetic after a minus sign; the
    // rest of the field is read past with the line. Called once, after `key_is` matched.
    unsigned long unsigned_value() {
        require_value();
        int c = _in.peek();
        while (c == '\t' || c == '\v' || c == '\f' || c == '\r') c = next();
        const bool negative = c == '-';
        if (c == '+' || c == '-') c = next();
        if (c < '0' || c > '9') throw std::invalid_argument("stoul");
        const unsigned long largest = std::numeric_limits<unsigned long>::max();
        unsigned long value = 0;
        bool overflow = false;
        for (; c >= '0' && c <= '9'; c = next()) {
            const unsigned long digit = (unsigned long)(c - '0');
            overflow = overflow || value > (largest - digit) / 10;
            value = value * 10 + digit;
        }
        if (overflow) throw std::out_of_range("stoul");
        return negative ? 0UL - value : value;
    }
  private:
    void require_value() {
        if (_after_key != ' ' || _in.peek() == '\n' || _in.peek() == EOF) {
            throw std::invalid_argument(_key + " requires a value");
        }
    }
    // Takes the character looked at and looks at the next one.
    int next() {
        _in.get();
        return _in.peek();
    }
    void skip_line() { _in.ignore(std::numeric_limits<std::streamsize>::max(), '\n'); }
    std::istream& _in;
    std::string _key;
    // The character that ended the key: a space, a line feed or EOF; 0 while it is unread.
    int _after_key = 0;
    bool _line_open = false;
};
#endif
