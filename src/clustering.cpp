#include "clustering.h"
#include <iostream>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <random>
#include <unordered_map>

using namespace std;

static float cosineSimilarity(const vector<float> &a, const vector<float> &b)
{
    if (a.size() != b.size())
        return 0.0f;

    float dot = 0.0f;
    for (size_t i = 0; i < a.size(); ++i)
        dot += a[i] * b[i];

    // dot product = cosine similarity for L2-normalized vectors
    return dot;
}

ClusterResult chineseWhisperClustering(
    const vector<vector<float>> &embeddings,
    float similarityThreshold,
    int iterations)
{
    int n = static_cast<int>(embeddings.size());
    ClusterResult result;
    result.labels.resize(n);

    if (n == 0)
    {
        result.numClusters = 0;
        return result;
    }

    // Build adjacency list (edges between faces above similarity threshold)
    vector<vector<pair<int, float>>> adjacency(n);

    cout << " Building similarity graph for " << n << " faces...\n";

    for (int i = 0; i < n; ++i)
    {
        for (int j = i + 1; j < n; ++j)
        {
            float sim = cosineSimilarity(embeddings[i], embeddings[j]);
            if (sim >= similarityThreshold)
            {
                adjacency[i].push_back({j, sim});
                adjacency[j].push_back({i, sim});
            }
        }
    }

    // Har node ka apna label
    for (int i = 0; i < n; ++i)
        result.labels[i] = i;

    // Iterate and propagate labels
    vector<int> order(n);
    iota(order.begin(), order.end(), 0);
    mt19937 rng(42);

    cout << "Running " << iterations << " iterations...\n";

    for (int iter = 0; iter < iterations; ++iter)
    {
        shuffle(order.begin(), order.end(), rng);

        bool changed = false;
        for (int idx : order)
        {
            if (adjacency[idx].empty())
                continue; // isolated node keeps its own label

            // tally neighbor votes
            unordered_map<int, float> labelWeights;
            for (const auto &[neighbor, weight] : adjacency[idx])
            {
                labelWeights[result.labels[neighbor]] += weight;
            }

            // pick highest weighted label
            int bestLabel = result.labels[idx];
            float bestWeight = -1.0f;
            for (const auto &[label, weight] : labelWeights)
            {
                if (weight > bestWeight)
                {
                    bestWeight = weight;
                    bestLabel = label;
                }
            }

            if (bestLabel != result.labels[idx])
            {
                result.labels[idx] = bestLabel;
                changed = true;
            }
        }

        if (!changed)
        {
            cout << "Converged at iteration " << (iter + 1) << ".\n";
            break;
        }
    }

    // Wapasse numbered from 0
    unordered_map<int, int> labelMap;
    int clusterCount = 0;
    for (int i = 0; i < n; ++i)
    {
        if (labelMap.find(result.labels[i]) == labelMap.end())
        {
            labelMap[result.labels[i]] = clusterCount++;
        }
        result.labels[i] = labelMap[result.labels[i]];
    }

    result.numClusters = clusterCount;
    cout << "    [CW] Found " << clusterCount << " clusters.\n";

    return result;
}
