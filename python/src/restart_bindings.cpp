// SPDX-License-Identifier: BSD-3-Clause
// Restart-to-disk bindings (docs/dev/python-surface.md, "Restart"; docs/dev/restart.md). A
// separate binding file from component_bindings.cpp because these types bring in a dependency
// (fuse::restart_io, gated by FUSE_ENABLE_HDF5) the rest of pfuse does not need -- the module
// layout's own "one file per layer-with-something-to-enforce-across-it" rule
// (docs/dev/python-surface.md, "Module layout") applies here: restart I/O is its own layer with
// its own dependency, unlike the ten merged layers model_bindings.cpp/component_bindings.cpp
// already cover.
//
// SCOPE (v1, issue #11's restart-binding half). `fuse::RestartWriter`/`RestartReader`
// (fuse/model/restart.hpp) are typed on ANY `fuse::ElementType` in C++; this binding supports
// exactly two numpy-native types -- float64 (fuse::ElementTypeOf<double>) and int64
// (fuse::ElementTypeOf<std::int64_t>) -- because those are the two a Python-authored component's
// own bound arrays and private counters are ever made of (pfuse.FieldRegistry.bind_numpy accepts
// float64 only; a Python int is int64). Every other fuse::ElementType (int8/16/32, unsigned,
// binary16, bfloat16, long double) is reachable from C++ only, exactly as docs/dev/restart.md's
// own "Python" limitation entry recorded before this file existed.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "errors.hpp"
#include "fuse/base/error.hpp"
#include "fuse/base/rational.hpp"
#include "fuse/model/restart.hpp"
#include "fuse/restart_io/hdf5_restart_io.hpp"

namespace py = pybind11;

namespace pfuse_py {

namespace {

/// A 1-D, C-contiguous, writeable-or-not numpy array of exactly `dtype`. Unlike
/// field_registry.hpp's `inspect_array()` (which exists to bind LIVE storage a component keeps
/// writing into, hence its lifetime/KeepAlive machinery), a restart call copies bytes out of (or
/// into) the array once, synchronously, during this one call -- no retained reference is ever
/// needed, so this checker is deliberately simpler and dtype-generic.
template <class T>
py::array_t<T, py::array::c_style> require_1d_array(py::handle obj, const char* what,
                                                     py::dtype expected) {
  if (!py::isinstance<py::array>(obj)) {
    FUSE_THROW(fuse::InvalidArgument,
              "{}: expected a numpy.ndarray, got {}", what,
              py::str(py::type::of(obj).attr("__name__")).cast<std::string>());
  }
  py::array arr = py::reinterpret_borrow<py::array>(obj);
  if (!arr.dtype().equal(expected)) {
    FUSE_THROW(fuse::InvalidArgument,
              "{}: dtype must be {}, got {} -- pfuse's restart binding does not cast (docs/dev/"
              "python-surface.md, 'Restart'); pass an array already of this dtype",
              what, py::str(expected).cast<std::string>(), py::str(arr.dtype()).cast<std::string>());
  }
  if (arr.ndim() != 1) {
    FUSE_THROW(fuse::InvalidArgument, "{}: expected a 1-D array, got {} dimensions", what,
              static_cast<int>(arr.ndim()));
  }
  if (!arr.attr("flags").attr("c_contiguous").cast<bool>()) {
    FUSE_THROW(fuse::InvalidArgument,
              "{}: the array is not C-contiguous; pass numpy.ascontiguousarray(a)", what);
  }
  auto ensured = py::array_t<T, py::array::c_style>::ensure(arr);
  if (!ensured) {
    FUSE_THROW(fuse::InvalidArgument, "{}: array did not convert to a C-contiguous {} buffer",
              what, py::str(expected).cast<std::string>());
  }
  return ensured;
}

py::dtype float64_dtype() { return py::dtype::of<double>(); }
py::dtype int64_dtype() { return py::dtype::of<std::int64_t>(); }

std::vector<std::int64_t> ids_from_array(py::array_t<std::int64_t, py::array::c_style>& ids) {
  return std::vector<std::int64_t>(ids.data(), ids.data() + ids.size());
}

}  // namespace

void bind_restart(py::module_& m) {
  py::enum_<fuse::restart_io::FileLayout>(m, "FileLayout",
      "fuse::restart_io::FileLayout (docs/dev/restart.md Section 4.4).")
      .value("SeparateMeshAndPoints", fuse::restart_io::FileLayout::SeparateMeshAndPoints,
            "<run>.mesh.h5 once, <run>.<period>.h5 per point.")
      .value("GrowingFile", fuse::restart_io::FileLayout::GrowingFile,
            "One file, copy-append-renamed per point.");

  py::enum_<fuse::ReadConversion>(m, "ReadConversion",
      "fuse::ReadConversion (docs/user/restart.md): how RestartReader.get_field()/get_scalar() "
      "resolve a stored element type that differs from the type asked for.")
      .value("Exact", fuse::ReadConversion::Exact, "refuse any type difference")
      .value("Widening", fuse::ReadConversion::Widening, "allow only a conversion proven exact")
      .value("AllowNarrowing", fuse::ReadConversion::AllowNarrowing,
            "allow a measured, reported narrowing");

  py::class_<fuse::ReadConversionReport>(m, "ReadConversionReport",
      "What a get_field()/get_scalar() call under ReadConversion.AllowNarrowing actually did.")
      .def_readonly("converted_any", &fuse::ReadConversionReport::converted_any)
      .def_readonly("max_absolute_change", &fuse::ReadConversionReport::max_absolute_change)
      .def_readonly("changed_count", &fuse::ReadConversionReport::changed_count)
      .def("__repr__", [](const fuse::ReadConversionReport& r) {
        return "ReadConversionReport(converted_any=" + std::string(r.converted_any ? "True" : "False") +
               ", max_absolute_change=" + std::to_string(r.max_absolute_change) +
               ", changed_count=" + std::to_string(r.changed_count) + ")";
      });

  py::class_<fuse::RestartWriter>(m, "RestartWriter",
      "The write side of one restart point (fuse::RestartWriter, fuse/model/restart.hpp). "
      "Handed to Component.write_restart() during Session.write_restart_point(); do not retain "
      "it past that call. put_field()/put_scalar() accept float64 or int64 numpy arrays/Python "
      "values only (docs/dev/python-surface.md, 'Restart').")
      .def("put_field",
          [](fuse::RestartWriter& w, const std::string& name, py::object ids_obj,
             py::object values_obj, int components, std::optional<std::int64_t> declared_global_size) {
            auto ids = require_1d_array<std::int64_t>(ids_obj, "put_field: ids", int64_dtype());
            const std::int64_t global_size =
                declared_global_size.value_or(static_cast<std::int64_t>(ids.size()));
            py::array values = py::reinterpret_borrow<py::array>(values_obj);
            const fuse::Result<void> r = [&]() -> fuse::Result<void> {
              if (values.dtype().equal(float64_dtype())) {
                auto v = require_1d_array<double>(values_obj, "put_field: values", float64_dtype());
                return w.put_field<double>(name, ids_from_array(ids),
                                           std::span<const double>(v.data(), v.size()),
                                           components, global_size);
              }
              if (values.dtype().equal(int64_dtype())) {
                auto v = require_1d_array<std::int64_t>(values_obj, "put_field: values",
                                                        int64_dtype());
                return w.put_field<std::int64_t>(name, ids_from_array(ids),
                                                 std::span<const std::int64_t>(v.data(), v.size()),
                                                 components, global_size);
              }
              FUSE_THROW(fuse::InvalidArgument,
                        "put_field: values dtype must be float64 or int64, got {}",
                        py::str(values.dtype()).cast<std::string>());
            }();
            if (!r.ok()) pfuse_py::raise_for(r);
          },
          py::arg("name"), py::arg("ids"), py::arg("values"), py::arg("components") = 1,
          py::arg("declared_global_size") = py::none(),
          "Writes one field's rows, keyed by ids (int64). declared_global_size defaults to "
          "len(ids) -- correct at a single rank; a multi-rank collective write must pass the "
          "SAME total explicitly on every rank.")
      .def("put_scalar",
          [](fuse::RestartWriter& w, const std::string& name, py::object value) {
            const fuse::Result<void> r = [&]() -> fuse::Result<void> {
              if (py::isinstance<py::int_>(value) && !py::isinstance<py::bool_>(value)) {
                return w.put_scalar<std::int64_t>(name, value.cast<std::int64_t>());
              }
              if (py::isinstance<py::float_>(value)) {
                return w.put_scalar<double>(name, value.cast<double>());
              }
              FUSE_THROW(fuse::InvalidArgument,
                        "put_scalar: value must be a Python int or float, got {}",
                        py::str(py::type::of(value).attr("__name__")).cast<std::string>());
            }();
            if (!r.ok()) pfuse_py::raise_for(r);
          },
          py::arg("name"), py::arg("value"))
      .def("put_scalar_rational",
          [](fuse::RestartWriter& w, const std::string& name, const fuse::Rational& value) {
            const fuse::Result<void> r = w.put_scalar_rational(name, value);
            if (!r.ok()) pfuse_py::raise_for(r);
          },
          py::arg("name"), py::arg("value"))
      .def("put_blob",
          [](fuse::RestartWriter& w, const std::string& name, py::bytes data,
             std::uint32_t version) {
            const std::string s = data;
            const auto* p = reinterpret_cast<const std::byte*>(s.data());
            const fuse::Result<void> r =
                w.put_blob(name, std::span<const std::byte>(p, s.size()), version);
            if (!r.ok()) pfuse_py::raise_for(r);
          },
          py::arg("name"), py::arg("data"), py::arg("version") = 0)
      .def("recorded_ids",
          [](const fuse::RestartWriter& w, const std::string& name) {
            const fuse::Result<std::vector<std::int64_t>> r = w.recorded_ids(name);
            if (!r.ok()) pfuse_py::raise_for(r);
            return r.value();
          },
          py::arg("name"));

  py::class_<fuse::RestartReader>(m, "RestartReader",
      "The read side of one restart point (fuse::RestartReader, fuse/model/restart.hpp). "
      "Handed to Component.read_restart() during Session.restore_restart_point(); do not "
      "retain it past that call.")
      .def("get_field",
          [](fuse::RestartReader& r, const std::string& name, py::object ids_obj,
             py::object out_obj, int components, fuse::ReadConversion conversion) {
            auto ids = require_1d_array<std::int64_t>(ids_obj, "get_field: ids", int64_dtype());
            py::array out = py::reinterpret_borrow<py::array>(out_obj);
            const fuse::Result<fuse::ReadConversionReport> rr = [&]()
                -> fuse::Result<fuse::ReadConversionReport> {
              if (out.dtype().equal(float64_dtype())) {
                auto o = require_1d_array<double>(out_obj, "get_field: out", float64_dtype());
                return r.get_field<double>(name, ids_from_array(ids),
                                           std::span<double>(o.mutable_data(), o.size()),
                                           components, conversion);
              }
              if (out.dtype().equal(int64_dtype())) {
                auto o = require_1d_array<std::int64_t>(out_obj, "get_field: out", int64_dtype());
                return r.get_field<std::int64_t>(name, ids_from_array(ids),
                                                 std::span<std::int64_t>(o.mutable_data(),
                                                                         o.size()),
                                                 components, conversion);
              }
              FUSE_THROW(fuse::InvalidArgument,
                        "get_field: out dtype must be float64 or int64, got {}",
                        py::str(out.dtype()).cast<std::string>());
            }();
            if (!rr.ok()) pfuse_py::raise_for(rr);
            return rr.value();
          },
          py::arg("name"), py::arg("ids"), py::arg("out"), py::arg("components") = 1,
          py::arg("conversion") = fuse::ReadConversion::Exact,
          "Reads rows keyed by ids (int64) into out (float64 or int64, pre-sized by the caller, "
          "written in place) and returns a ReadConversionReport.")
      .def("get_scalar",
          [](fuse::RestartReader& r, const std::string& name, const std::string& dtype,
             fuse::ReadConversion conversion) -> py::tuple {
            if (dtype == "int64" || dtype == "int") {
              std::int64_t value = 0;
              const fuse::Result<fuse::ReadConversionReport> rr =
                  r.get_scalar<std::int64_t>(name, value, conversion);
              if (!rr.ok()) pfuse_py::raise_for(rr);
              return py::make_tuple(py::int_(value), py::cast(rr.value()));
            }
            if (dtype != "float64" && dtype != "float") {
              FUSE_THROW(fuse::InvalidArgument,
                        "get_scalar: dtype must be 'float64'/'float' or 'int64'/'int', got '{}'",
                        dtype);
            }
            double value = 0.0;
            const fuse::Result<fuse::ReadConversionReport> rr =
                r.get_scalar<double>(name, value, conversion);
            if (!rr.ok()) pfuse_py::raise_for(rr);
            return py::make_tuple(py::float_(value), py::cast(rr.value()));
          },
          py::arg("name"), py::arg("dtype") = "float64",
          py::arg("conversion") = fuse::ReadConversion::Exact,
          "Returns (value, ReadConversionReport). dtype ('float64' or 'int64') selects the "
          "stored type to read as, matching whatever put_scalar() wrote.")
      .def("get_scalar_rational",
          [](fuse::RestartReader& r, const std::string& name) {
            const fuse::Result<fuse::Rational> rr = r.get_scalar_rational(name);
            if (!rr.ok()) pfuse_py::raise_for(rr);
            return rr.value();
          },
          py::arg("name"))
      .def("get_blob",
          [](fuse::RestartReader& r, const std::string& name) -> py::tuple {
            std::uint32_t version = 0;
            const fuse::Result<std::vector<std::byte>> rr = r.get_blob(name, version);
            if (!rr.ok()) pfuse_py::raise_for(rr);
            const auto& bytes = rr.value();
            return py::make_tuple(
                py::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size()), version);
          },
          py::arg("name"))
      .def("has_id",
          [](fuse::RestartReader& r, const std::string& name, std::int64_t id) {
            const fuse::Result<bool> rr = r.has_id(name, id);
            if (!rr.ok()) pfuse_py::raise_for(rr);
            return rr.value();
          },
          py::arg("name"), py::arg("id"));
}

}  // namespace pfuse_py
