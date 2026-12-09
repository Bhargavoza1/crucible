#pragma once
// act_train_app's data (Phase 13): record_app's demo files (with images) read as
// tools/vla_openarm.py reads them. The files are indexed without their images; training
// unpacks a group of episodes at a time on several threads, in the background, while the
// GPU trains on the group before.
//
// Frames: every image frame of an episode (one each 'every' steps: the demo file's). A
// frame's state: the first 'state' obs numbers at its step; its label: the expert's next
// 'chunk' actions from its step (the episode's last action repeated past its end). Only
// the expert's successful episodes are used. Held out: the first file's episodes
// i % val_every == 0; every other episode (all files) trains.
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "forge/env/demo_file.h"

namespace act_train_app {

struct EpisodeRef {
    int file = 0, ep = 0;
};

struct Dataset {
    std::vector<forge::DemoIndex> files;
    std::vector<EpisodeRef> train, val;
    std::string task;
    int size = 0, every = 0, all_cams = 0, state = 0, act = 0, chunk = 0;
    std::vector<int> cams;  // the file's camera ids the model sees, in order
    size_t frame_bytes() const { return cams.size() * size_t(size) * size * 3; }
    const forge::DemoIndexEpisode& ep(const EpisodeRef& r) const {
        return files[size_t(r.file)].episodes[size_t(r.ep)];
    }
    int frames(const EpisodeRef& r) const;  // usable image frames of an episode
    size_t frames(const std::vector<EpisodeRef>& eps) const;
};

// Throws on files of different tasks, without images, or with other sizes.
Dataset load_dataset(const std::vector<std::string>& paths, int max_episodes, int val_every, const std::vector<int>& cams,
                     int state, int chunk);

// The state's mean / std over the training frames (population, + 1e-6). Columns
// [vel_begin, vel_end) get std 1e30 when velocity is false (they then read as 0).
void state_stats(const Dataset& d, bool velocity, int vel_begin, int vel_end, std::vector<float>& mean,
                 std::vector<float>& stdev);

// Unpacked frames of some episodes: images [n][cams][size][size][3] (the model's
// cameras), states [n][state] (raw), labels [n][chunk][act].
struct Group {
    std::vector<uint8_t> images;
    std::vector<float> state, label;
    size_t n = 0;
};
void unpack(const Dataset& d, const std::vector<EpisodeRef>& eps, int threads, Group& g);

// One epoch's training groups, unpacked one ahead in a background thread.
class Loader {
public:
    Loader(const Dataset& d, int pool, int threads, uint64_t seed);
    ~Loader();
    Loader(const Loader&) = delete;
    Loader& operator=(const Loader&) = delete;
    // Start an epoch: the training episodes in a random order (seed, epoch), 'pool' a group.
    void start_epoch(int epoch);
    // The epoch's next group (waits for it); null when the epoch is over.
    std::unique_ptr<Group> next();

private:
    void stop();
    const Dataset& d_;
    int pool_, threads_;
    uint64_t seed_;
    std::thread worker_;
    std::mutex m_;
    std::condition_variable cv_;
    std::unique_ptr<Group> ready_;
    std::exception_ptr error_;  // from the background thread, rethrown by next()
    bool done_ = true, quit_ = false;
};

}  // namespace act_train_app
