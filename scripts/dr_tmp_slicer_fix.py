import re

if __name__ == "__main__":
    replaces: dict[str, str] = { "SparseDR_intersectBrick_m_abstractObjectPtrs(selfId," : "intersectBrick(" }

    print("Temporary slicer fix...")


    # castRayMega

    with open("SparseDR/shaders_glsl/castRayMega.comp") as comp_f_read:
        lines: list[str] = comp_f_read.readlines()
        lines.insert(1, "#extension GL_EXT_shader_atomic_float : require\n")

        for i in range(len(lines)):
            for before, after in replaces.items():
                lines[i] = lines[i].replace(before, after)

    with open("SparseDR/shaders_glsl/castRayMega.comp", "w") as comp_f_write:
        comp_f_write.writelines(lines)


    # castRayGradMega

    replaces = {}
    replaces_re: dict[str, str] = { r"relax_pt->.*?\." : r"relax_pt." }

    with open("SparseDR/shaders_glsl/castRayGradMega.comp") as comp_f_read:
        lines: list[str] = comp_f_read.readlines()
        lines.insert(1, "#extension GL_EXT_shader_atomic_float : require\n")

        for i in range(len(lines)):
            for before, after in replaces.items():
                lines[i] = lines[i].replace(before, after)
            for before, after in replaces_re.items():
                patt = re.compile(before)

                if lines[i].find("relax_pt->") != -1:
                    # print("BEFORE:", lines[i])

                    lines[i] = re.sub(patt, after, lines[i])
                    # print("AFTER :", lines[i])

    with open("SparseDR/shaders_glsl/castRayGradMega.comp", "w") as comp_f_write:
        comp_f_write.writelines(lines)



    # castRayBorderGradMega

    replaces = {}
    replaces_re: dict[str, str] = { r"relax_pt->.*?\." : r"relax_pt." }

    with open("SparseDR/shaders_glsl/castRayBorderGradMega.comp") as comp_f_read:
        lines: list[str] = comp_f_read.readlines()
        lines.insert(1, "#extension GL_EXT_shader_atomic_float : require\n")

        for i in range(len(lines)):
            for before, after in replaces.items():
                lines[i] = lines[i].replace(before, after)
            for before, after in replaces_re.items():
                patt = re.compile(before)

                if lines[i].find("relax_pt->") != -1:
                    # print("BEFORE:", lines[i])

                    lines[i] = re.sub(patt, after, lines[i])
                    # print("AFTER :", lines[i])

    with open("SparseDR/shaders_glsl/castRayBorderGradMega.comp", "w") as comp_f_write:
        comp_f_write.writelines(lines)



    # castRayBorderGradSVMMega

    replaces = {}
    replaces_re: dict[str, str] = { r"relax_pt->.*?\." : r"relax_pt." }

    with open("SparseDR/shaders_glsl/castRayBorderGradSVMMega.comp") as comp_f_read:
        lines: list[str] = comp_f_read.readlines()
        lines.insert(1, "#extension GL_EXT_shader_atomic_float : require\n")

        for i in range(len(lines)):
            for before, after in replaces.items():
                lines[i] = lines[i].replace(before, after)
            for before, after in replaces_re.items():
                patt = re.compile(before)

                if lines[i].find("relax_pt->") != -1:
                    # print("BEFORE:", lines[i])

                    lines[i] = re.sub(patt, after, lines[i])
                    # print("AFTER :", lines[i])

    with open("SparseDR/shaders_glsl/castRayBorderGradSVMMega.comp", "w") as comp_f_write:
        comp_f_write.writelines(lines)


    # common_glsl.h

    replaces = { "float3" : "vec3" }

    with open("SparseDR/shaders_glsl/common_glsl.h") as comp_f_read:
        lines: list[str] = comp_f_read.readlines()

        for i in range(len(lines)):
            for before, after in replaces.items():
                lines[i] = lines[i].replace(before, after)

    with open("SparseDR/shaders_glsl/common_glsl.h", "w") as comp_f_write:
        comp_f_write.writelines(lines)


    # SparseDR_glsl.h

    overridden_methods = [
        "  virtual void buffersToGPU  (uint32_t dr_buffer_flags) override;\n",
        "  virtual void buffersFromGPU(uint32_t dr_buffer_flags) override;\n",
        "\n",
    ]

    with open("SparseDR/SparseDR_glsl.h") as comp_f_read:
        lines: list[str] = comp_f_read.readlines()

        for i in range(len(lines)):
            if lines[i].startswith("protected"):
                for j in range(len(overridden_methods)):
                    lines.insert(i+j, overridden_methods[j])
                break

    with open("SparseDR/SparseDR_glsl.h", "w") as comp_f_write:
        comp_f_write.writelines(lines)

    print("Temporary slicer fix DONE")