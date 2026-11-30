/**
 * @file testRngThread.hpp
 * @author Mark Krumholz
 * @brief Unit tests for the RngThread class.
 * @details
 * This file contains unit tests for the RngThread class, which implements
 * thread-safe random number generation. The tests cover the construction of
 * the RngThread class, the generation of random numbers, the seeding of
 * the random number generator, and the separate pcg streams that keep a
 * fixed seed from giving every MPI rank (or a resumed run and the run it
 * resumes) the same random sequence -- see utils::rngStreamBase().
 * @date 2024-07-03
 * @copyright Copyright (c) 2026 Mark Krumholz. All rights reserved.
 */

#ifndef TESTRNGTHREAD_HPP
#define TESTRNGTHREAD_HPP

#include "../../src/utils/RngThread.hpp"
#ifdef _OPENMP
#   include <omp.h>
#endif // _OPENMP
#include <cstdint>
#include <iostream>
#include <random>
#include <set>
#include <utility>
#include <vector>

auto testRngThread() -> int
{
    // Test generation of random numbers
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double rand1 = dist(utils::rng()());
    const double rand2 = dist(utils::rng()());
    if (rand1 == rand2) {
        std::cerr << "testRngThread: Random number generation failed: "
                  << "two consecutive calls returned the same value: "
                  << rand1 << "\n";
        return 1;
    }

    // Test seeding of random number generator
    const uint64_t seed = 42;
    utils::rng().seed(seed);
    const double randSeeded1 = dist(utils::rng()());
    utils::rng().seed(seed);
    const double randSeeded2 = dist(utils::rng()());
    if (randSeeded1 != randSeeded2) {
        std::cerr << "testRngThread: Random number generation with seed failed: "
                  << "two calls with the same seed returned different values: "
                  << randSeeded1 << " and " << randSeeded2 << "\n";
        return 1;
    }

    // Test seeding onto a specific stream: thread 0's engine must be on
    // stream streamBase + 0, matching a pcg64 constructed directly with
    // that seed and stream, reproducibly; a different stream base must
    // give a different sequence for the same seed
    const auto streamA = utils::rngStreamBase(0, 0);
    const auto streamB = utils::rngStreamBase(1, 0);
    utils::rng().seed(seed, streamA);
    const auto rawA1 = utils::rng()()();
    utils::rng().seed(seed, streamA);
    const auto rawA2 = utils::rng()()();
    utils::RngType direct(seed, streamA);
    if (rawA1 != rawA2 || rawA1 != direct()) {
        std::cerr << "testRngThread: seeding with a stream base was not "
                  << "reproducible, or did not put thread 0 on stream "
                  << "streamBase + 0\n";
        return 1;
    }
    utils::rng().seed(seed, streamB);
    if (utils::rng()()() == rawA1) {
        std::cerr << "testRngThread: the same seed on two different stream "
                  << "bases gave the same first draw\n";
        return 1;
    }

    // Test that a state saved on one stream restores that stream, not
    // just its position, even after re-seeding onto another stream --
    // what Cluster's rng-state constructor relies on to replay a
    // cluster drawn on any rank's (or run segment's) own stream
    {
        utils::rng().seed(seed, utils::rngStreamBase(3, 7));
        static_cast<void>(utils::rng()()());
        const utils::RngState saved = utils::rng().getState();
        const auto expected1 = utils::rng()()();
        const auto expected2 = utils::rng()()();
        utils::rng().seed(seed, streamA);
        utils::rng().setState(saved);
        const auto got1 = utils::rng()()();
        const auto got2 = utils::rng()()();
        if (got1 != expected1 || got2 != expected2) {
            std::cerr << "testRngThread: restoring a state saved on one "
                      << "stream, after re-seeding onto another, did not "
                      << "reproduce the saved stream's own sequence\n";
            return 1;
        }
    }

    // Test rngStreamBase(): distinct for every (rank, run segment), with
    // ranks spaced 2^32 streams apart (room for that many threads each),
    // and run segments kept in the high 64 bits
    {
        std::set<utils::RngType::state_type> bases;
        for (unsigned long rank = 0; rank < 4; ++rank) {
            for (const unsigned long segment : { 0UL, 1UL, 5000UL, (1UL << 62U) }) {
                bases.insert(utils::rngStreamBase(rank, segment));
            }
        }
        const auto rankStride = utils::rngStreamBase(1, 0) - utils::rngStreamBase(0, 0);
        const auto segmentStride = utils::rngStreamBase(0, 1) - utils::rngStreamBase(0, 0);
        if (bases.size() != 16 ||
            rankStride != (static_cast<utils::RngType::state_type>(1) << 32U) ||
            segmentStride != (static_cast<utils::RngType::state_type>(1) << 64U)) {
            std::cerr << "testRngThread: rngStreamBase() did not give distinct, "
                      << "correctly spaced stream bases\n";
            return 1;
        }
    }

#ifdef _OPENMP
    // Test that different threads produce different random numbers
    const int nThreads = 4;
    std::vector<double> randThread(nThreads);
    #pragma omp parallel num_threads(nThreads)
    {
        const int threadNum = omp_get_thread_num();
        randThread[threadNum] = dist(utils::rng()());
    }
    for (int i = 0; i < nThreads; ++i) {
        for (int j = i + 1; j < nThreads; ++j) {
            if (randThread[i] == randThread[j]) {
                std::cerr << "testRngThread: Random number generation in threads failed: "
                          << "threads " << i << " and " << j << " returned the same value: "
                          << randThread[i] << "\n";
                return 1;
            }
        }
    }

    // Regression test for a fixed seed giving every MPI rank the same
    // random sequence: emulate two ranks in this one process, each
    // seeded with the same seed but its own rank's stream base, and
    // check that all 2 * nThreads engines' first draws differ. Seeding
    // with the seed alone (as SimControls used to, whatever the rank)
    // gives both "ranks" identical draws.
    std::vector<double> rankDraws;
    for (unsigned long rank = 0; rank < 2; ++rank) {
        utils::rng().seed(seed, utils::rngStreamBase(rank, 0));
        std::vector<double> draws(nThreads);
        #pragma omp parallel num_threads(nThreads)
        {
            draws[omp_get_thread_num()] = dist(utils::rng()());
        }
        rankDraws.insert(rankDraws.end(), draws.begin(), draws.end());
    }
    if (std::set<double>(rankDraws.begin(), rankDraws.end()).size() != rankDraws.size()) {
        std::cerr << "testRngThread: two emulated MPI ranks seeded with the "
                  << "same seed share a random sequence\n";
        return 1;
    }
#endif // _OPENMP

    // Test that getState() changes after drawing a random number
    utils::rng().seed(seed);
    const utils::RngState stateBefore = utils::rng().getState();
    dist(utils::rng()());
    const utils::RngState stateAfter = utils::rng().getState();
    if (stateBefore == stateAfter) {
        std::cerr << "testRngThread: getState() did not change after "
                  << "drawing a random number\n";
        return 1;
    }

    // Test that getState()/setState() round-trip: saving the state,
    // drawing some numbers, then restoring the saved state should
    // reproduce exactly the same sequence of numbers
    utils::rng().seed(seed);
    const utils::RngState savedState = utils::rng().getState();
    const double origDraw1 = dist(utils::rng()());
    const double origDraw2 = dist(utils::rng()());
    utils::rng().setState(savedState);
    const double restoredDraw1 = dist(utils::rng()());
    const double restoredDraw2 = dist(utils::rng()());
    if (origDraw1 != restoredDraw1 || origDraw2 != restoredDraw2) {
        std::cerr << "testRngThread: getState()/setState() round-trip failed: "
                  << "restoring a saved state did not reproduce the same "
                  << "sequence of random numbers (expected " << origDraw1
                  << ", " << origDraw2 << ", got " << restoredDraw1 << ", "
                  << restoredDraw2 << ")\n";
        return 1;
    }

#ifdef _OPENMP
    // Test that getState() is private to the calling thread, like the
    // rng engine itself
    std::vector<utils::RngState> stateThread(nThreads);
    #pragma omp parallel num_threads(nThreads)
    {
        const int threadNum = omp_get_thread_num();
        stateThread[threadNum] = utils::rng().getState();
    }
    for (int i = 0; i < nThreads; ++i) {
        for (int j = i + 1; j < nThreads; ++j) {
            if (stateThread[i] == stateThread[j]) {
                std::cerr << "testRngThread: getState() in threads failed: "
                          << "threads " << i << " and " << j
                          << " returned the same state\n";
                return 1;
            }
        }
    }
#endif // _OPENMP

    return 0; // Passed
}

#endif // TESTRNGTHREAD_HPP