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
// the first field as the longest key asked about and the value of a key the reader knows are kept;
// the rest is read past, so a comment or an unused field of any length costs no memory.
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
        if (_after_key != ' ' || _in.peek() == '\n' || _in.peek() == EOF) {
            throw std::invalid_argument(_key + " requires a value");
        }
        std::string field;
        for (int c = _in.peek(); c != ' ' && c != '\n' && c != EOF; c = _in.peek()) {
            field.push_back((char)_in.get());
        }
        return field;
    }
  private:
    void skip_line() { _in.ignore(std::numeric_limits<std::streamsize>::max(), '\n'); }
    std::istream& _in;
    std::string _key;
    // The character that ended the key: a space, a line feed or EOF; 0 while it is unread.
    int _after_key = 0;
    bool _line_open = false;
};
#endif
