#include "libKriging/utils/lk_armadillo.hpp"

#include "libKriging/KrigingLoader.hpp"
#include "libKriging/utils/jsonutils.hpp"
#include "libKriging/utils/nlohmann/json.hpp"
#include "libKriging/utils/utils.hpp"

#include <cassert>

KrigingLoader::KrigingType KrigingLoader::describe(std::string filename) {
  std::string content;

  std::ifstream f(filename);
  nlohmann::json j = nlohmann::json::parse(f);

  uint32_t version = j["version"].template get<uint32_t>();
  if (version < 2 || version > 3) {
    throw std::runtime_error(
        asString("Bad version to load from '", filename, "'; found ", version, ", requires 2 or 3"));
  }
  content = j["content"].template get<std::string>();

  if (content == "Kriging") {
    if (j.contains("noise_model")) {
      std::string nm = j["noise_model"].template get<std::string>();
      if (nm == "Nugget")
        return KrigingType::NuggetKriging;
      if (nm == "Heterogeneous")
        return KrigingType::NoiseKriging;
    }
    return KrigingType::Kriging;
  } else if (content == "NoiseKriging") {
    return KrigingType::NoiseKriging;
  } else if (content == "NuggetKriging") {
    return KrigingType::NuggetKriging;
  } else if (content == "WarpKriging") {
    return KrigingType::WarpKriging;
  } else if (content == "MLPKriging") {
    return KrigingType::MLPKriging;
  } else if (content == "NestedKriging") {
    return KrigingType::NestedKriging;
  } else if (content == "MultiOutputKriging") {
    return KrigingType::MultiOutputKriging;
  } else {
    return KrigingType::Unknown;
  }
}