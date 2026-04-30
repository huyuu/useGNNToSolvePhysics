


class InteruptLock {
public:
    InteruptLock() {
        state_ = saveAndDisableInterrupts();
    }

    ~InteruptLock() {
        restoreInterrupts(state_);
    }

    InteruptLock(const InteruptLock&) = delete;
    InteruptLock& operator=(const InteruptLock&) = delete;

private:
    uint32_t state_;
    uint32_t register |= (1 << 3);
}