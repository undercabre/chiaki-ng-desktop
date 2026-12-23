// Detects a playback clock that runs ahead of the stream.
//
// Decoded frames get synthetic timestamps that advance once per received frame, while the
// playback clock follows wall time. When the stream stalls, the clock moves on and the
// timestamps do not, so from then on every frame arrives "late" by the length of the stall.
// Nothing makes up for that on its own: the clock has to be moved back.
//
// Feed it one sample per queued frame. It only reports a correction once every frame of a
// whole window was late, so jitter and stalls followed by a catch-up burst are left alone.
#ifndef CHIAKI_GUI_PLAYBACKCLOCK_H
#define CHIAKI_GUI_PLAYBACKCLOCK_H

#include <algorithm>
#include <cstdint>

class PlaybackClockGuard
{
public:
    static constexpr int64_t kWindowUs = 250000;
    static constexpr int kMinFrames = 8;
    static constexpr int64_t kMinThresholdUs = 50000;

    void reset() { frames = 0; }

    // lag_us: playback clock minus the frame's timestamp at the time it is queued.
    // Returns how far to move the clock back, or 0 to leave it alone. The result is the
    // smallest lag of the window, so the clock never ends up behind the newest frame, which
    // pl_queue_update() would reject.
    int64_t update(int64_t now_us, int64_t lag_us, int64_t frame_duration_us)
    {
        if (lag_us <= std::max(2 * frame_duration_us, kMinThresholdUs)) {
            reset();
            return 0;
        }
        if (frames == 0) {
            window_begin_us = now_us;
            min_lag_us = lag_us;
        }
        min_lag_us = std::min(min_lag_us, lag_us);
        frames++;
        if (frames < kMinFrames || now_us - window_begin_us < kWindowUs)
            return 0;
        reset();
        return min_lag_us;
    }

private:
    int frames = 0;
    int64_t window_begin_us = 0;
    int64_t min_lag_us = 0;
};

#endif // CHIAKI_GUI_PLAYBACKCLOCK_H
