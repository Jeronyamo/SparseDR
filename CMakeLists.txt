cmake_minimum_required(VERSION 3.15)

project(LiteRT C CXX)

include(litert.cmake)

include(cmake/kslicer_configs.cmake)
litert_import(dependencies)
litert_import(utils)
litert_import(core)
litert_import(sdf)

litert_import(MultiRenderer)
litert_import(SparseDR)
