#!/bin/sh
glslangValidator -V packXYMega.comp -o packXYMega.comp.spv -DGLSL -I.. -I/home/abudak/repos/SparseDR/dependencies/1st-party/LiteMath -I/home/abudak/kernel_slicer/TINYSTL 
glslangValidator -V castRayGradMega.comp -o castRayGradMega.comp.spv -DGLSL -I.. -I/home/abudak/repos/SparseDR/dependencies/1st-party/LiteMath -I/home/abudak/kernel_slicer/TINYSTL 
glslangValidator -V castRayMega.comp -o castRayMega.comp.spv -DGLSL -I.. -I/home/abudak/repos/SparseDR/dependencies/1st-party/LiteMath -I/home/abudak/kernel_slicer/TINYSTL 
glslangValidator -V castRayBorderGradSVMMega.comp -o castRayBorderGradSVMMega.comp.spv -DGLSL -I.. -I/home/abudak/repos/SparseDR/dependencies/1st-party/LiteMath -I/home/abudak/kernel_slicer/TINYSTL 
glslangValidator -V castRayBorderGradMega.comp -o castRayBorderGradMega.comp.spv -DGLSL -I.. -I/home/abudak/repos/SparseDR/dependencies/1st-party/LiteMath -I/home/abudak/kernel_slicer/TINYSTL 
