// -*- c-basic-offset: 4; indent-tabs-mode: nil -*-
#ifndef CONFIG_LINE_H
#define CONFIG_LINE_H

#include <algorithm>
#include <stdexcept>
#include <string>

// One line of a fabric config file: fields separated by single spaces, of which a reader uses
// the first two, a key and its value. No field is copied until a reader asks for the value of a
// key it knows, so a long comment or a line with an unknown key costs nothing beyond the line.
class ConfigLine {
  public:
    explicit ConfigLine(const std::string& line)
        : _line(line), _key_end(std::min(line.find(' '), line.size())) {}

    // An empty line, a line that starts with a space and a comment state no setting.
    bool states_a_setting() const { return !_line.empty() && _line[0] != ' ' && _line[0] != '#'; }

    bool key_is(const char* key) const { return _line.compare(0, _key_end, key) == 0; }

    // The field after the key, up to the next space.
    std::string value() const {
        const size_t start = _key_end + 1;
        if (start >= _line.size()) {
            throw std::invalid_argument(_line.substr(0, _key_end) + " requires a value");
        }
        return _line.substr(start, _line.find(' ', start) - start);
    }

  private:
    const std::string& _line;
    const size_t _key_end;
};

#endif
