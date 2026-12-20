// Three 20 KiB pages, alternating between {0,1} and {2}. Entries are
// tracked in physical 8-byte cells. Each of the eight waves consumes a
// cell once between its publication and reuse, even in a partial M tile.
struct PublicationAudit {
    static constexpr unsigned page_bytes = 20480;
    static constexpr unsigned slots = page_bytes / sizeof(Pair);
    static constexpr unsigned all_waves = (1u << 8) - 1;
    struct State {
        unsigned published = 0;
        unsigned consumers = 0;
        bool pending = false;
    };
    std::vector<State> cells;
    uintptr_t base;
    unsigned steps, lane = 0, epoch = 0;
    unsigned counts[3] = {};
    size_t writes = 0, reads = 0;

    PublicationAudit(const void *ptr, unsigned n)
        : cells(3 * slots), base(uintptr_t(ptr)), steps(n) {}

    unsigned index(const void *ptr, unsigned bytes) const {
        const auto delta = uintptr_t(ptr) - base;
        if (delta > 3 * page_bytes - bytes || uintptr_t(ptr) % bytes)
            fail("shared bounds or alignment");
        return unsigned(delta / sizeof(Pair));
    }

    void put(void *ptr, Pair value) {
        unsigned i = index(ptr, sizeof(Pair)), page = i / slots;
        auto &s = cells[i];
        if (s.pending) fail("duplicate shared producer");
        if (s.published && s.published == epoch) fail("overwrite before release");
        if (s.published && s.consumers != all_waves) fail("overwritten before all readers");
        if (page == 2 ? epoch % 2 == 0 : epoch % 2 != 0) fail("write to live page");
        s.pending = true;
        counts[page]++;
        writes++;
        std::memcpy(ptr, &value, sizeof(value));
    }

    Quad get(const void *ptr) {
        unsigned i = index(ptr, sizeof(Quad));
        for (unsigned j = i; j < i + 2; j++) {
            auto &s = cells[j];
            if (!s.published || s.pending || s.published != epoch) fail("read before publication");
            unsigned bit = 1u << (lane / 64);
            if (s.consumers & bit) fail("duplicate wave read");
            s.consumers |= bit;
            reads++;
        }
        Quad value;
        std::memcpy(&value, ptr, sizeof(value));
        return value;
    }

    void publish() {
        const unsigned first = 3 * (epoch / 2) + (epoch % 2) * 2;
        if (first >= steps) fail("excess publication");
        for (unsigned page = 0; page < 3; page++) {
            const bool wanted = epoch % 2 ? page == 2 : (page < 2 && first + page < steps);
            if (counts[page] != slots * wanted) fail("incorrect published page count");
            if (!wanted) continue;
            for (unsigned i = page * slots; i < (page + 1) * slots; i++) {
                if (!cells[i].pending) fail("incomplete shared page");
                cells[i] = {epoch + 1, 0, false};
            }
            counts[page] = 0;
        }
        epoch++;
    }

    void finish() const {
        const size_t expected = size_t(steps) * slots;
        if (epoch != (2 * steps + 1) / 3 || writes != expected || reads != expected * 8)
            fail("incomplete schedule");
        for (const auto &s : cells)
            if (s.pending || (s.published && s.consumers != all_waves)) fail("unfinished shared use");
    }
};
inline thread_local PublicationAudit *audit;
