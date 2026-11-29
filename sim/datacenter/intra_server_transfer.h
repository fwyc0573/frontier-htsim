// -*- c-basic-offset: 4; indent-tabs-mode: nil -*-
#ifndef INTRA_SERVER_TRANSFER_H
#define INTRA_SERVER_TRANSFER_H

/*
 * A transfer between two GPUs of one server. It sends no network packet:
 * it completes a fixed duration after it starts, which the traffic matrix
 * gives as the NVLink time of the transfer. Its data arrives and its sender
 * is done at the same instant: it then reports the "received at" and
 * "finished at" lines of a network flow and fires its done triggers, so a
 * ring step can wait on it like on a network hop.
 */

#include <iostream>
#include <string>
#include <vector>
#include "config.h"
#include "eventlist.h"
#include "trigger.h"

class IntraServerTransfer : public EventSource, public TriggerTarget {
public:
    IntraServerTransfer(EventList& eventlist, const std::string& name, flowid_t flowid,
                        uint64_t bytes, simtime_picosec duration)
        : EventSource(eventlist, name), _flowid(flowid), _bytes(bytes), _duration(duration) {}

    void start_at(simtime_picosec start) { eventlist().sourceIsPending(*this, start + _duration); }
    void add_done_trigger(Trigger& trigger) { _done_triggers.push_back(&trigger); }

    virtual void activate() { eventlist().sourceIsPendingRel(*this, _duration); }

    virtual void doNextEvent() {
        std::cout << "Flow " << str() << " flow_id " << _flowid << " received at "
                  << timeAsUs(eventlist().now()) << std::endl;
        std::cout << "Flow " << str() << " flow_id " << _flowid << " finished at "
                  << timeAsUs(eventlist().now()) << " total bytes " << _bytes << std::endl;
        for (Trigger* trigger : _done_triggers) {
            trigger->activate();
        }
    }

private:
    flowid_t _flowid;
    uint64_t _bytes;
    simtime_picosec _duration;
    std::vector<Trigger*> _done_triggers;
};

#endif
