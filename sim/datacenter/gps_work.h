// -*- c-basic-offset: 4; indent-tabs-mode: nil -*-
#ifndef GPS_WORK_H
#define GPS_WORK_H

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>

// Exact picoseconds of service. Dividing an interval among k flows can leave a
// fraction, and repeated arrivals and departures need not have a bounded common
// denominator. Store just the fractional digits in mixed radix, shared by one
// sender: with bases [2,3], digits [1,2] mean 1/2 + 2/6 ps. Integer-only GPS
// needs no digits. No products of denominators, approximation or external library.
class GpsWork {
public:
    using Bases = std::vector<uint64_t>;
    using Wide = __uint128_t;  // at most a uint64_t duration times the active flow count

    explicit GpsWork(Wide ps = 0) : _ps(ps) {}
    Wide ceil_ps() const { return _ps + !_digits.empty(); }
    size_t precision() const { return _digits.size(); }

    bool operator<(const GpsWork& other) const {
        return _ps != other._ps ? _ps < other._ps : _digits < other._digits;
    }

    GpsWork times(uint64_t k, const Bases& bases) const {
        GpsWork result(*this);
        Wide carry = 0;
        for (size_t i = _digits.size(); i-- > 0;) {
            Wide v = Wide(_digits[i]) * k + carry;
            result._digits[i] = v % bases[i];
            carry = v / bases[i];
        }
        result._ps = _ps * k + carry;
        result.trim();
        return result;
    }

    GpsWork divided_by(uint64_t k, Bases& bases) const {
        GpsWork result(_ps / k);
        Wide remainder = _ps % k;
        for (size_t i = 0; i < bases.size() && (remainder || i < precision()); ++i) {
            Wide v = remainder * bases[i] + digit(i);
            result._digits.push_back(v / k);
            remainder = v % k;
        }
        if (remainder) {
            bases.push_back(k);
            result._digits.push_back(remainder);
        }
        result.trim();
        return result;
    }

    void subtract(const GpsWork& other, const Bases& bases) {
        assert(!(*this < other));
        _digits.resize(std::max(precision(), other.precision()));
        uint64_t borrow = 0;
        for (size_t i = precision(); i-- > 0;) {
            uint64_t sub = other.digit(i) + borrow;
            borrow = _digits[i] < sub;
            _digits[i] = borrow ? bases[i] - sub + _digits[i] : _digits[i] - sub;
        }
        _ps -= other._ps + borrow;
        trim();
    }

private:
    uint64_t digit(size_t i) const { return i < precision() ? _digits[i] : 0; }
    void trim() { while (!_digits.empty() && !_digits.back()) _digits.pop_back(); }
    Wide _ps;
    std::vector<uint64_t> _digits;
};

#endif
