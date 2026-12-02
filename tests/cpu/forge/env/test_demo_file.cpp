// Phase 9b: demonstration files (forge/env/demo_file.h): write, read back.
#include <cstdio>
#include <string>

#include <gtest/gtest.h>

#include "forge/env/demo_file.h"

using namespace forge;

TEST(DemoFile, WriteAndReadBack) {
    const std::string path = ::testing::TempDir() + "crucible_demo_test.bin";
    DemoEpisode a, b;
    for (int t = 0; t < 3; ++t) {
        for (int k = 0; k < 2; ++k) a.obs.push_back(float(10 * t + k));
        a.expert.push_back(0.5f * t);
        a.executed.push_back(0.5f * t + 0.1f);
        a.reward.push_back(float(t));
    }
    a.final_obs = {7.0f, 8.0f};
    a.success = true;
    a.noise = 0.25f;
    b.final_obs = {1.0f, 2.0f};  // an empty episode is allowed
    {
        DemoWriter w(path, "panda_pick", 2, 1);
        w.write(a);
        w.write(b);
        EXPECT_EQ(w.episodes(), 2);
        DemoEpisode bad = a;
        bad.expert.pop_back();
        EXPECT_THROW(w.write(bad), std::runtime_error);
    }
    const DemoFile d = read_demo_file(path);
    EXPECT_EQ(d.task, "panda_pick");
    EXPECT_EQ(d.obs_dim, 2);
    EXPECT_EQ(d.act_dim, 1);
    ASSERT_EQ(d.episodes.size(), 2u);
    EXPECT_EQ(d.episodes[0].obs, a.obs);
    EXPECT_EQ(d.episodes[0].expert, a.expert);
    EXPECT_EQ(d.episodes[0].executed, a.executed);
    EXPECT_EQ(d.episodes[0].reward, a.reward);
    EXPECT_EQ(d.episodes[0].final_obs, a.final_obs);
    EXPECT_TRUE(d.episodes[0].success);
    EXPECT_EQ(d.episodes[0].noise, 0.25f);
    EXPECT_EQ(d.episodes[1].steps(), 0);
    EXPECT_FALSE(d.episodes[1].success);
    const DemoFile first = read_demo_file(path, 1);  // max_episodes
    ASSERT_EQ(first.episodes.size(), 1u);
    EXPECT_EQ(first.episodes[0].obs, a.obs);
    std::remove(path.c_str());
    EXPECT_THROW(read_demo_file(path), std::runtime_error);
}

// Version 2: camera images, compressed, back byte for byte; the frame count must
// match the steps (one frame every 'every' steps).
TEST(DemoFile, ImagesWriteAndReadBack) {
    const std::string path = ::testing::TempDir() + "crucible_demo_images.bin";
    const DemoImages im{2, 4, 3, 2};  // 2 cameras, 4 x 3 pixels, every 2nd step
    DemoEpisode a;
    for (int t = 0; t < 5; ++t) {  // 5 steps -> frames at steps 0, 2, 4
        a.obs.push_back(float(t));
        a.expert.push_back(0.0f);
        a.executed.push_back(0.0f);
        a.reward.push_back(0.0f);
    }
    a.final_obs = {9.0f};
    for (size_t i = 0; i < 3 * im.frame_bytes(); ++i) a.images.push_back(uint8_t((i * 7) % 251));
    {
        DemoWriter w(path, "panda_pick", 1, 1, im);
        w.write(a);
        DemoEpisode bad = a;
        bad.images.resize(2 * im.frame_bytes());
        EXPECT_THROW(w.write(bad), std::runtime_error) << "2 frames for 5 steps";
        EXPECT_EQ(w.image_bytes_raw(), 3 * im.frame_bytes());
    }
    const DemoFile d = read_demo_file(path);
    EXPECT_EQ(d.version, 2);
    EXPECT_EQ(d.images.cameras, 2);
    EXPECT_EQ(d.images.width, 4);
    EXPECT_EQ(d.images.height, 3);
    EXPECT_EQ(d.images.every, 2);
    ASSERT_EQ(d.episodes.size(), 1u);
    EXPECT_EQ(d.episodes[0].images, a.images);
    EXPECT_EQ(d.episodes[0].obs, a.obs);
    std::remove(path.c_str());
}

// Phase 13: the index (episodes without images, the first obs_cols obs columns) and
// each episode's images read on their own match what was written, also after an
// episode whose images are skipped.
TEST(DemoFile, IndexAndImagesOnDemand) {
    const std::string path = ::testing::TempDir() + "crucible_demo_index.bin";
    const DemoImages im{2, 4, 3, 2};  // 2 cameras, 4 x 3 pixels, every 2nd step
    std::vector<DemoEpisode> eps(3);
    for (int i = 0; i < 3; ++i) {
        DemoEpisode& e = eps[size_t(i)];
        const int T = 3 + 2 * i;
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < 3; ++k) e.obs.push_back(float(100 * i + 10 * t + k));
            for (int k = 0; k < 2; ++k) e.expert.push_back(0.5f * t + k + i);
            for (int k = 0; k < 2; ++k) e.executed.push_back(-1.0f);
            e.reward.push_back(float(t));
        }
        e.final_obs = {1.0f, 2.0f, 3.0f};
        e.success = i != 1;
        const int frames = (T + 1) / 2;
        for (size_t b = 0; b < size_t(frames) * im.frame_bytes(); ++b) e.images.push_back(uint8_t((b * 7 + i) % 251));
    }
    {
        DemoWriter w(path, "openarm_handover", 3, 2, im);
        for (const auto& e : eps) w.write(e);
    }
    const DemoIndex d = index_demo_file(path, 0, 2);  // keep obs columns 0, 1
    EXPECT_EQ(d.task, "openarm_handover");
    EXPECT_EQ(d.obs_dim, 3);
    EXPECT_EQ(d.obs_cols, 2);
    EXPECT_EQ(d.images.cameras, 2);
    ASSERT_EQ(d.episodes.size(), 3u);
    std::FILE* f = std::fopen(path.c_str(), "rb");
    ASSERT_NE(f, nullptr);
    for (int i : {2, 0, 1}) {  // out of order: each read seeks on its own
        const DemoIndexEpisode& x = d.episodes[size_t(i)];
        const DemoEpisode& e = eps[size_t(i)];
        ASSERT_EQ(x.steps, e.steps());
        EXPECT_EQ(x.success, e.success);
        for (int t = 0; t < x.steps; ++t)
            for (int k = 0; k < 2; ++k) EXPECT_EQ(x.obs[size_t(t) * 2 + k], e.obs[size_t(t) * 3 + k]);
        EXPECT_EQ(x.expert, e.expert);
        EXPECT_EQ(x.frames, (x.steps + 1) / 2);
        EXPECT_EQ(read_demo_images(f, d, x), e.images);
    }
    std::fclose(f);
    EXPECT_EQ(index_demo_file(path, 2).episodes.size(), 2u);  // max_episodes
    EXPECT_THROW(index_demo_file(path, 0, 4), std::runtime_error);  // obs_cols > obs_dim
    std::remove(path.c_str());
}
