// This checker applies to the 160 x 256 x 64 two-page C500 schedule only.
// Each 8-byte slot has one producer and one consumer per wave. A read and a
// subsequent overwrite need a block barrier, even when the host model happens
// to execute all consumers first.
struct PublicationAudit {
    static constexpr unsigned slots = 20480 / sizeof(Pair);
    static constexpr unsigned page_bytes = 32768;
    static constexpr unsigned all_waves = (1u << 8) - 1;
    struct State {
        unsigned last_read = 0;
        unsigned consumers = 0;
        bool pending = false;
        bool valid = false;
    };
    State pages[2][slots];
    uintptr_t base;
    unsigned epoch = 1;
    unsigned lane = 0;
    unsigned writes = 0;

    explicit PublicationAudit(const void *data) : base(uintptr_t(data)) {}

    State *lookup(const void *address, unsigned bytes) {
        const auto delta = uintptr_t(address) - base;
        const auto offset = delta % page_bytes;
        if (delta >= 2 * page_bytes || offset + bytes > slots * sizeof(Pair) ||
            (uintptr_t(address) % bytes)) {
            fail("shared bounds or alignment");
        }
        return &pages[delta / page_bytes][offset / sizeof(Pair)];
    }

    void put(void *address, Pair value) {
        auto &slot = *lookup(address, sizeof(Pair));
        const auto page = (uintptr_t(address) - base) / page_bytes;
        if (slot.pending) fail("duplicate shared producer");
        if (slot.last_read == epoch) fail("overwrite without intervening barrier");
        if (slot.valid && slot.consumers != all_waves) fail("overwritten before all readers");
        if (page != (epoch - 1) % 2) fail("wrong write page");
        slot.pending = true;
        ++writes;
        std::memcpy(address, &value, sizeof(value));
    }

    Quad get(const void *address) {
        auto *pair = lookup(address, sizeof(Quad));
        const unsigned wave_bit = 1u << (lane / 64);
        for (int i = 0; i < 2; ++i) {
            auto &slot = pair[i];
            if (slot.pending || !slot.valid) fail("read before publication");
            if (slot.consumers & wave_bit) fail("duplicate shared read within wave");
            slot.consumers |= wave_bit;
            slot.last_read = epoch;
        }
        Quad value;
        std::memcpy(&value, address, sizeof(value));
        return value;
    }

    void publish() {
        if (writes != slots) fail("incomplete shared publication");
        for (auto &slot : pages[(epoch - 1) % 2]) {
            if (!slot.pending) fail("missing shared write");
            slot.pending = false;
            slot.valid = true;
            slot.consumers = 0;
        }
        ++epoch;
        writes = 0;
    }

    void finish() const {
        if (writes) fail("unpublished shared writes");
        for (auto &page : pages) {
            for (auto &slot : page) {
                if (slot.valid && slot.consumers != all_waves) fail("incomplete shared reads");
            }
        }
    }
};
inline thread_local PublicationAudit *audit;
