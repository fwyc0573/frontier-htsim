// -*- c-basic-offset: 4; indent-tabs-mode: nil -*-
#ifndef INTRA_SERVER_TRANSFER_H
#define INTRA_SERVER_TRANSFER_H

#include <iostream>
#include <queue>
#include <string>
#include <tuple>
#include <vector>
#include "config.h"
#include "eventlist.h"
#include "gps_work.h"
#include "trigger.h"

class IntraServerTransfer;
class IntraServerSenderEgress;

// GPS service belongs to each sender, but a delivery can trigger work on any
// sender in this same picosecond. Order all visible completions in one place.
class IntraServerCoordinator : public EventSource {
public:
    explicit IntraServerCoordinator(EventList& events)
        : EventSource(events, "NVLink coordinator"), _timer(events.nullHandle()) {}
    void add_sender(IntraServerSenderEgress& sender) { _senders.push_back(&sender); }
    void start_at(IntraServerTransfer& transfer, flowid_t id, uint64_t seq, simtime_picosec when) {
        _starts.push({when, id, seq, &transfer});
        reschedule();
    }
    void push_ready_finish(IntraServerTransfer& transfer, flowid_t id, uint64_t seq) {
        _ready_finishes.push({0, id, seq, &transfer});  // order only by (id, seq)
    }
    void reschedule();
    void doNextEvent() override;

private:
    struct Pending {
        simtime_picosec time;
        flowid_t id;
        uint64_t seq;  // matrix order breaks ties for flows without explicit IDs
        IntraServerTransfer* transfer;
        bool operator<(const Pending& other) const {
            return std::tie(time, id, seq) > std::tie(other.time, other.id, other.seq);
        }
    };
    std::priority_queue<Pending> _starts, _arrivals, _ready_finishes;
    std::vector<IntraServerSenderEgress*> _senders;
    EventList::Handle _timer;
    bool _in_step = false;
};

class IntraServerSenderEgress {
public:
    explicit IntraServerSenderEgress(IntraServerCoordinator& coordinator) : _coordinator(coordinator) {
        _coordinator.add_sender(*this);
    }
    IntraServerCoordinator& coordinator() const { return _coordinator; }
    void start(IntraServerTransfer& transfer, flowid_t id, uint64_t seq, simtime_picosec tx);
    void advance();
    std::pair<bool, simtime_picosec> next_finish_time() const {
        if (_active.empty()) return {false, 0};
        auto dt = _active.front().work.times(_active.size(), _bases).ceil_ps();
        if (dt > UINT64_MAX - _last) return {false, 0};
        return {true, _last + simtime_picosec(dt)};
    }

private:
    struct Entry {
        GpsWork work;
        flowid_t id;
        uint64_t seq;
        IntraServerTransfer* transfer;
        bool operator<(const Entry& other) const {
            return std::tie(work, id, seq) < std::tie(other.work, other.id, other.seq);
        }
    };
    IntraServerCoordinator& _coordinator;
    std::vector<Entry> _active;  // positive work, sorted by remaining service, id, seq
    GpsWork::Bases _bases;
    simtime_picosec _last = 0;
};

class IntraServerTransfer : public EventSource, public TriggerTarget {
public:
    IntraServerTransfer(EventList& eventlist, const std::string& name, flowid_t flowid,
                        uint64_t bytes, simtime_picosec delay, IntraServerSenderEgress* egress = nullptr,
                        simtime_picosec tx = 0, uint64_t seq = 0)
        : EventSource(eventlist, name), _flowid(flowid), _bytes(bytes), _delay(delay),
          _egress(egress), _coordinator(egress ? &egress->coordinator() : nullptr), _tx(tx), _seq(seq) {}

    void start_at(simtime_picosec start) {
        if (_coordinator) _coordinator->start_at(*this, _flowid, _seq, start);
        else if (_delay <= UINT64_MAX - start) eventlist().sourceIsPending(*this, start + _delay);
    }
    bool has_start_trigger() const { return !_start_triggers.empty(); }
    void add_start_trigger(Trigger& trigger) { _start_triggers.push_back(&trigger); }
    void add_done_trigger(Trigger& trigger) { _done_triggers.push_back(&trigger); }
    void activate() override {
        if (_egress) {
            assert(!_started);
            _started = true;
            _egress->start(*this, _flowid, _seq, _tx);
            for (Trigger* trigger : _start_triggers) trigger->activate();
            _start_triggers.clear();
        } else {
            const simtime_picosec now = eventlist().now();
            if (_delay <= UINT64_MAX - now) eventlist().sourceIsPending(*this, now + _delay);
        }
    }
    simtime_picosec delay() const { return _delay; }
    void doNextEvent() override { deliver(); }  // legacy fixed-duration transfer
    void deliver() {
        std::cout << "Flow " << str() << " flow_id " << _flowid << " received at "
                  << timeAsUs(eventlist().now()) << std::endl;
        std::cout << "Flow " << str() << " flow_id " << _flowid << " finished at "
                  << timeAsUs(eventlist().now()) << " total bytes " << _bytes << std::endl;
        for (Trigger* trigger : _done_triggers) trigger->activate();
    }

private:
    flowid_t _flowid;
    uint64_t _bytes;
    simtime_picosec _delay;
    IntraServerSenderEgress* _egress;
    IntraServerCoordinator* _coordinator;
    simtime_picosec _tx;
    uint64_t _seq;
    bool _started = false;
    std::vector<Trigger*> _start_triggers, _done_triggers;
};

inline void IntraServerSenderEgress::start(IntraServerTransfer& transfer, flowid_t id, uint64_t seq,
                                         simtime_picosec tx) {
    if (_last != EventList::now()) advance();  // account at the old rate before joining
    if (tx == 0) {
        _coordinator.push_ready_finish(transfer, id, seq);
    } else {
        Entry entry{GpsWork(tx), id, seq, &transfer};
        _active.insert(std::upper_bound(_active.begin(), _active.end(), entry), entry);
    }
    _coordinator.reschedule();
}

inline void IntraServerSenderEgress::advance() {
    GpsWork elapsed(EventList::now() - _last);
    _last = EventList::now();
    while (!_active.empty()) {
        const GpsWork first = _active.front().work;
        const GpsWork until_finish = first.times(_active.size(), _bases);
        bool finished = !(elapsed < until_finish);
        const GpsWork share = finished ? first : elapsed.divided_by(_active.size(), _bases);
        size_t precision = 0;
        for (auto& entry : _active) {
            entry.work.subtract(share, _bases);
            precision = std::max(precision, entry.work.precision());
        }
        if (!finished) {
            _bases.resize(precision);
            return;
        }
        // A fractional finish frees its share immediately. Spend the rest of
        // this picosecond at the new rate before exposing integer-time events.
        auto it = _active.begin();
        while (it != _active.end() && it->work.ceil_ps() == 0) {
            _coordinator.push_ready_finish(*it->transfer, it->id, it->seq);
            ++it;
        }
        _active.erase(_active.begin(), it);
        elapsed.subtract(until_finish, _bases);
    }
    _bases.clear();
}

inline void IntraServerCoordinator::reschedule() {
    if (_in_step) return;
    bool pending = false;
    simtime_picosec next = UINT64_MAX;
    auto consider = [&](simtime_picosec time) { pending = true; next = std::min(next, time); };
    if (!_ready_finishes.empty()) consider(eventlist().now());
    if (!_starts.empty()) consider(_starts.top().time);
    if (!_arrivals.empty()) consider(_arrivals.top().time);
    for (const auto* sender : _senders) {
        auto finish = sender->next_finish_time();
        if (finish.first) consider(finish.second);
    }
    if (_timer != eventlist().nullHandle()) {
        if (pending && _timer->first == next) return;
        eventlist().cancelPendingSourceByHandle(*this, _timer);
    }
    _timer = pending ? eventlist().sourceIsPendingGetHandle(*this, next) : eventlist().nullHandle();
}

inline void IntraServerCoordinator::doNextEvent() {
    auto now = eventlist().now();
    if (eventlist().hasPendingAt(now)) {
        _timer = eventlist().sourceIsPendingGetHandle(*this, now);
        return;  // network arrivals and their immediate triggers can release more work
    }
    _timer = eventlist().nullHandle();
    _in_step = true;
    while (!_starts.empty() && _starts.top().time == now) {
        auto start = _starts.top();
        _starts.pop();
        const bool yield = start.transfer->has_start_trigger();
        start.transfer->activate();
        if (yield) {
            _in_step = false;
            reschedule();
            return;  // dispatch start triggers before choosing a same-time finish
        }
    }
    for (auto* sender : _senders) {
        auto finish = sender->next_finish_time();
        if (finish.first && finish.second <= now) sender->advance();
    }
    while (!_ready_finishes.empty() || (!_arrivals.empty() && _arrivals.top().time == now)) {
        bool arrival = !_arrivals.empty() && _arrivals.top().time == now;
        if (arrival && !_ready_finishes.empty()) {
            const auto& a = _arrivals.top();
            const auto& f = _ready_finishes.top();
            arrival = std::tie(a.id, a.seq) < std::tie(f.id, f.seq);
        }
        auto& queue = arrival ? _arrivals : _ready_finishes;
        auto item = queue.top();
        queue.pop();
        auto delay = item.transfer->delay();
        if (!arrival && delay > 0) {
            if (delay <= UINT64_MAX - now) {
                item.time = now + delay;
                _arrivals.push(item);
            }
            continue;
        }
        _in_step = false;
        item.transfer->deliver();
        reschedule();
        return;  // let EventList dispatch triggers before choosing the next delivery
    }
    _in_step = false;
    reschedule();
}

#endif
