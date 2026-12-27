#pragma once
#include <filesystem>
#include <string>
#include <vector>

// Return a space-separated report for selected log files or a complete sweep CSV.
std::string Richardson(const std::filesystem::path& source,
                       const std::vector<int>& grids = {},
                       const std::string& suffix = "");
