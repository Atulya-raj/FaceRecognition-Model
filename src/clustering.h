#ifndef CLUSTERING_H
#define CLUSTERING_H

#include <vector>

struct ClusterResult
{
    std::vector<int> labels; // cluster label per face (0-indexed)
    int numClusters;         // total number of clusters found
};

ClusterResult chineseWhisperClustering(
    const std::vector<std::vector<float>> &embeddings,
    float similarityThreshold = 0.6f,
    int iterations = 100);

#endif
