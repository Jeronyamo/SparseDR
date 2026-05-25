#include <vector>
#include <memory>
#include <fstream>
#include <iomanip>
#include <sstream>


#include "benchmark.h"
#ifdef USE_GPU
#include "vk_context.h"
#endif

int main(int argc, const char** argv)
{
  if (argc > 1)
  {
    if (std::string(argv[1]) == "--benchmark")
    {
      SparseDRBenchmark benchmark{};
      benchmark.setConfig("./SparseDR/benchmark/configs/default.blk");
      benchmark.run();
    }
  }
  printf("SparseDR MAIN exit\n");
#ifdef USE_GPU
  vk_utils::globalContextDestroy();
  printf("SparseDR MAIN exit GPU\n");
#endif
  return 0;
}