#include <hdf5.h>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct ScanState {
    std::size_t datasets{};
    std::size_t payload_reads{};
    std::string error;
};

static herr_t visit_object(hid_t root, const char* name, const H5O_info_t* info, void* opaque)
{
    auto& state = *static_cast<ScanState*>(opaque);
    if(info->type != H5O_TYPE_DATASET) return 0;
    ++state.datasets;
    hid_t dataset = H5Dopen2(root, name, H5P_DEFAULT);
    if(dataset < 0) { state.error = std::string("open dataset: ") + name; return -1; }
    hid_t space = H5Dget_space(dataset);
    hid_t type = H5Dget_type(dataset);
    if(space < 0 || type < 0) {
        state.error = std::string("read metadata: ") + name;
        if(space >= 0) H5Sclose(space);
        if(type >= 0) H5Tclose(type);
        H5Dclose(dataset);
        return -1;
    }

    const hssize_t points = H5Sget_simple_extent_npoints(space);
    const bool variable = H5Tis_variable_str(type) > 0 || H5Tdetect_class(type, H5T_VLEN) > 0;
    if(points > 0 && !variable) {
        const int rank = H5Sget_simple_extent_ndims(space);
        std::vector<hsize_t> start(rank > 0 ? rank : 1, 0);
        std::vector<hsize_t> count(rank > 0 ? rank : 1, 1);
        hid_t memspace = rank > 0 ? H5Screate_simple(rank, count.data(), nullptr)
                                  : H5Screate(H5S_SCALAR);
        if(rank > 0) H5Sselect_hyperslab(space, H5S_SELECT_SET, start.data(), nullptr,
                                         count.data(), nullptr);
        std::vector<unsigned char> value(H5Tget_size(type));
        if(memspace < 0 || value.empty() ||
           H5Dread(dataset, type, memspace, space, H5P_DEFAULT, value.data()) < 0) {
            state.error = std::string("read first element: ") + name;
            if(memspace >= 0) H5Sclose(memspace);
            H5Tclose(type); H5Sclose(space); H5Dclose(dataset);
            return -1;
        }
        ++state.payload_reads;
        H5Sclose(memspace);
    }
    H5Tclose(type); H5Sclose(space); H5Dclose(dataset);
    return 0;
}

int main(int argc, char** argv)
{
    if(argc != 2) { std::cerr << "usage: hdf5_scan ROOT\n"; return 2; }
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
    std::size_t files = 0, datasets = 0, reads = 0, failures = 0;
    for(const auto& entry : fs::recursive_directory_iterator(argv[1])) {
        if(!entry.is_regular_file() || entry.path().extension() != ".h5") continue;
        ++files;
        hid_t file = H5Fopen(entry.path().c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        ScanState state;
        if(file < 0 || H5Ovisit(file, H5_INDEX_NAME, H5_ITER_NATIVE, visit_object, &state) < 0) {
            ++failures;
            std::cout << "FAIL\t" << entry.path().string() << "\t"
                      << (file < 0 ? "open file" : state.error) << "\n";
        } else {
            std::cout << "PASS\t" << entry.path().string() << "\t"
                      << state.datasets << "\t" << state.payload_reads << "\n";
        }
        if(file >= 0) H5Fclose(file);
        datasets += state.datasets;
        reads += state.payload_reads;
    }
    std::cerr << "HDF5_SCAN files=" << files << " datasets=" << datasets
              << " first_element_reads=" << reads << " failures=" << failures << "\n";
    return failures ? 1 : 0;
}

