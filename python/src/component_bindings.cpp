// SPDX-License-Identifier: BSD-3-Clause
// fuse.Component (the Python-facing base class) and ForwardingComponent (the bridge into
// fuse::Component), StepContext, RunnerConfig, RunStats, and Session (owns a graph copy +
// registry + fuse::Runner, mirroring upstream soma.Session -- docs/dev/python-surface.md).
//
// -----------------------------------------------------------------------------------------
// THE GIL (docs/dev/python-surface.md, "The GIL")
// -----------------------------------------------------------------------------------------
// Released around exactly the calls that do real work and touch no Python object: fuse::
// validate()/lower()/schedule(), the portions of Session.initialize() that call them plus
// fuse::Runner::initialize(), and Session.run()/run_period()'s own instruction-stream walk.
// ForwardingComponent reacquires the GIL before every callback into the Python object, and
// catches py::error_already_set (which FETCHES the Python error, clearing the interpreter's
// indicator) to convert it into a fuse::Result<void> failure the C++ runtime can unwind
// through normally; the stashed exception is re-raised VERBATIM once control returns to the
// binding boundary (Session::rethrow_pending()).
//
// -----------------------------------------------------------------------------------------
// NEWTON: NATIVE COMPONENTS ONLY
// -----------------------------------------------------------------------------------------
// Component::implicit() is never exposed to a Python Component subclass: ForwardingComponent
// always returns nullptr from implicit(). The EXISTING fuse::verify_newton_capability_support()
// (src/runtime/checkpoint_support.cpp) already refuses a Newton region whose member's
// capabilities() does not set kCapabilityResidual, with E-NEWTON-CAPABILITY -- this covers a
// ForwardingComponent with the default (unclaimed) capabilities honestly, with NO new code
// needed here (see test_newton.py's own test that makes this existing refusal fire; note that the EXISTING
// message's C++-specific guidance -- "override Component::implicit()" -- does not apply to a
// Python reader).
// What IS new here: a Python component that tries to CLAIM kCapabilityResidual/
// kCapabilityLinearization via its own CAPABILITIES attribute (lying about a capability
// ForwardingComponent can never actually back, since implicit() always returns nullptr) is
// refused immediately, at Session.add_component() time, with a message that says why in terms
// a Python reader can act on.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "errors.hpp"
#include "field_registry.hpp"
#include "fuse/base/error.hpp"
#include "fuse/backend/native_backend.hpp"
#include "fuse/backend/serial_backend.hpp"
#include "fuse/ir/lowering.hpp"
#include "fuse/model/capabilities.hpp"
#include "fuse/model/coupling_graph.hpp"
#include "fuse/model/validate.hpp"
#include "fuse/runtime/component.hpp"
#include "fuse/runtime/restart.hpp"
#include "fuse/runtime/runner.hpp"
#include "fuse/schedule/clock.hpp"
#include "fuse/schedule/plan.hpp"

// Both headers below declare only backend-agnostic types (FileLayout, Provenance; an int
// MPI_Comm_c2f handle, never mpi.h) -- see each header's own top comment -- so they are safe
// to include regardless of FUSE_ENABLE_HDF5/FUSE_ENABLE_MPI; only CALLING the functions they
// declare needs fuse::restart_io actually linked in, guarded below by PFUSE_HAVE_RESTART_IO
// (set by python/CMakeLists.txt exactly when it links that target) and FUSE_HAVE_MPI.
#include "fuse/restart_io/hdf5_restart_io.hpp"
#include "fuse/restart_io/hdf5_restart_io_mpi.hpp"

#include "fuse/base/config.hpp"
#if FUSE_HAVE_MPI
#include <mpi.h>
#endif

namespace py = pybind11;

namespace pfuse_py {

/// The Python-facing base class. Deliberately NOT a pybind11 trampoline over fuse::Component:
/// fuse::ComponentSet::add() takes a unique_ptr<Component>, and handing it a trampoline whose
/// real owner is the Python object would be double ownership for one lifetime.
/// ForwardingComponent (below) holds a strong reference to the Python object instead.
class PyComponentBase {
 public:
  explicit PyComponentBase(std::string name) : name_(std::move(name)) {
    if (name_.empty()) {
      FUSE_THROW(fuse::InvalidArgument,
                "Component: the name must be non-empty and must match a component name in "
                "the coupling graph");
    }
  }
  virtual ~PyComponentBase() = default;
  [[nodiscard]] const std::string& name() const noexcept { return name_; }

 private:
  std::string name_;
};

/// Bridges a Python object into fuse::Component. See this file's own header comment for the
/// GIL policy and the Newton-capability restriction.
class ForwardingComponent final : public fuse::Component {
 public:
  ForwardingComponent(py::object obj, std::string name, PyFieldRegistry registry)
      : obj_(std::move(obj)),
        name_(std::move(name)),
        registry_(std::move(registry)),
        keep_(registry_.keep()) {
    has_save_ = py::hasattr(obj_, "save_state");
    has_restore_ = py::hasattr(obj_, "restore_state");
    rollback_ = has_save_ && has_restore_;
    has_write_restart_ = py::hasattr(obj_, "write_restart");
    has_read_restart_ = py::hasattr(obj_, "read_restart");
    restart_form_a_ = has_write_restart_ && has_read_restart_;
    has_save_blob_ = py::hasattr(obj_, "save_restart_blob");
    has_load_blob_ = py::hasattr(obj_, "load_restart_blob");
    restart_form_b_ = has_save_blob_ && has_load_blob_;
    capabilities_ = compute_capabilities();
  }

  ~ForwardingComponent() override {
    py::gil_scoped_acquire gil;
    obj_ = py::object();
    pending_ = py::object();
    registry_ = PyFieldRegistry{};
    keep_.reset();
  }

  [[nodiscard]] std::string name() const override { return name_; }

  fuse::Result<void> register_fields(fuse::FieldRegistry& registry,
                                     const fuse::CouplingGraph& graph) override {
    return call("register_fields", [&](py::object& fn) {
      PyFieldRegistry view = (&registry == &registry_.raw())
                                 ? registry_
                                 : PyFieldRegistry{&registry, keep_};
      view.set_graph(&graph);
      fn(py::cast(std::move(view)), py::cast(graph, py::return_value_policy::reference));
    });
  }

  fuse::Result<void> advance(const fuse::StepContext& ctx) override {
    return call("advance", [&](py::object& fn) { fn(py::cast(ctx)); });
  }

  fuse::Result<void> save_state() override {
    if (!has_save_) return fuse::Result<void>::success();
    return call("save_state", [](py::object& fn) { fn(); });
  }

  fuse::Result<void> restore_state() override {
    if (!has_restore_) return fuse::Result<void>::success();
    return call("restore_state", [](py::object& fn) { fn(); });
  }

  [[nodiscard]] bool supports_rollback() const { return rollback_; }
  [[nodiscard]] std::uint64_t capabilities() const override { return capabilities_; }

  /// Form A (docs/dev/restart.md): forwards to the Python object's own write_restart(writer)/
  /// read_restart(reader) when both exist -- the SAME hasattr-inferred pattern
  /// save_state()/restore_state() already use for kCapabilityRollback, not a CAPABILITIES claim
  /// (restart.cpp's write_restart_point()/restore_restart_point() never call either method for a
  /// component that declares neither restart capability bit, so a component with no methods
  /// pays nothing and claims nothing). `writer`/`reader` are passed by reference
  /// (py::return_value_policy::reference): they are valid only for the duration of this one
  /// call, never retained by the Python side.
  fuse::Result<void> write_restart(fuse::RestartWriter& writer) override {
    if (!has_write_restart_) return fuse::Result<void>::success();
    return call("write_restart", [&](py::object& fn) {
      fn(py::cast(writer, py::return_value_policy::reference));
    });
  }
  fuse::Result<void> read_restart(fuse::RestartReader& reader) override {
    if (!has_read_restart_) return fuse::Result<void>::success();
    return call("read_restart", [&](py::object& fn) {
      fn(py::cast(reader, py::return_value_policy::reference));
    });
  }

  /// Form B: forwards to save_restart_blob()/load_restart_blob() when both exist. The Python
  /// side returns/accepts `bytes`; `restart_blob_version()` reads an optional RESTART_BLOB_
  /// VERSION class/instance attribute (default 0), the same "class or instance, read once"
  /// convention CAPABILITIES already uses.
  fuse::Result<std::vector<std::byte>> save_restart_blob() override {
    if (!has_save_blob_) return std::vector<std::byte>{};
    py::gil_scoped_acquire gil;
    try {
      py::object fn = obj_.attr("save_restart_blob");
      const py::bytes result = fn();
      const std::string s = result;
      return std::vector<std::byte>(reinterpret_cast<const std::byte*>(s.data()),
                                    reinterpret_cast<const std::byte*>(s.data()) + s.size());
    } catch (py::error_already_set& e) {
      pending_ = e.value();
      return fuse::Failure{"E-PY-CALLBACK",
                          "component '" + name_ + "'.save_restart_blob() raised: " + e.what()};
    } catch (const std::exception& e) {
      return fuse::Failure{"E-PY-CALLBACK",
                          "component '" + name_ + "'.save_restart_blob() failed: " + e.what()};
    } catch (...) {
      return fuse::Failure{"E-PY-CALLBACK",
                          "component '" + name_ +
                              "'.save_restart_blob() threw a non-std exception"};
    }
  }
  fuse::Result<void> load_restart_blob(std::span<const std::byte> bytes,
                                       std::uint32_t written_by_version) override {
    if (!has_load_blob_) return fuse::Result<void>::success();
    return call("load_restart_blob", [&](py::object& fn) {
      fn(py::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size()),
         written_by_version);
    });
  }
  [[nodiscard]] std::uint32_t restart_blob_version() const override {
    if (py::hasattr(obj_, "RESTART_BLOB_VERSION")) {
      return obj_.attr("RESTART_BLOB_VERSION").cast<std::uint32_t>();
    }
    return 0;
  }

  /// Always false: a Python component is always an in-process peer, never a participant-ABI
  /// ExternalStepComponent. Not an override point in v1.
  [[nodiscard]] bool is_externally_driven() const noexcept override { return false; }

  /// Always nullptr: see this file's own header comment, "NEWTON: NATIVE COMPONENTS ONLY".
  [[nodiscard]] fuse::ImplicitComponent* implicit() override { return nullptr; }

  [[nodiscard]] bool has_pending() const { return static_cast<bool>(pending_); }

  /// Re-raises the Python exception this component swallowed, if any. Called at the binding
  /// boundary with the GIL held.
  void rethrow_pending() {
    if (!pending_) return;
    py::object value = pending_;
    pending_ = py::object();
    PyErr_SetObject(reinterpret_cast<PyObject*>(Py_TYPE(value.ptr())), value.ptr());
    throw py::error_already_set();
  }

 private:
  /// Reads the Python object's own CAPABILITIES attribute (class or instance; default 0),
  /// ORs in kCapabilityRollback from the inferred save_state/restore_state pair, and REFUSES
  /// immediately if the result claims kCapabilityResidual or kCapabilityLinearization: those
  /// two bits mean "Component::implicit() returns a usable ImplicitComponent*", which
  /// ForwardingComponent can never back (it always returns nullptr -- see this file's header
  /// comment). A component that is honest and says nothing about these two bits is NOT
  /// refused here; it is refused later, by fuse::verify_newton_capability_support() itself,
  /// only if it is actually placed in a Newton-selected region (test_newton.py's own test
  /// proves that existing refusal fires for the honest-default case).
  [[nodiscard]] std::uint64_t compute_capabilities() const {
    std::uint64_t declared = 0;
    if (py::hasattr(obj_, "CAPABILITIES")) {
      declared = obj_.attr("CAPABILITIES").cast<std::uint64_t>();
    }
    if ((declared & (fuse::kCapabilityResidual | fuse::kCapabilityLinearization)) != 0) {
      FUSE_THROW(
          fuse::InvalidArgument,
          "component '{}' declares CAPABILITIES including kCapabilityResidual and/or "
          "kCapabilityLinearization, but pfuse does not expose Component.implicit() to a "
          "Python subclass in v1 (docs/dev/python-surface.md, 'Components implemented in "
          "Python') -- there is no fuse::ImplicitComponent behind this component for a "
          "Newton-solved region to call back into. Use a native (C++) component for a member "
          "of a Newton-solved implicit coupling group; a Python component may still be a "
          "member of a Picard/Aitken/IQN-ILS-accelerated one.",
          name_);
    }
    return declared | (rollback_ ? fuse::kCapabilityRollback : std::uint64_t{0}) |
           (restart_form_a_ ? fuse::kCapabilityRestartFormA : std::uint64_t{0}) |
           (restart_form_b_ ? fuse::kCapabilityRestartFormB : std::uint64_t{0});
  }

  template <class F>
  fuse::Result<void> call(const char* method, F&& body) {
    py::gil_scoped_acquire gil;
    try {
      py::object fn = obj_.attr(method);
      body(fn);
      return fuse::Result<void>::success();
    } catch (py::error_already_set& e) {
      pending_ = e.value();
      return fuse::Failure{"E-PY-CALLBACK",
                          "component '" + name_ + "'." + method + "() raised: " + e.what()};
    } catch (const std::exception& e) {
      return fuse::Failure{"E-PY-CALLBACK",
                          "component '" + name_ + "'." + method + "() failed: " + e.what()};
    } catch (...) {
      return fuse::Failure{"E-PY-CALLBACK",
                          "component '" + name_ + "'." + method + "() threw a non-std exception"};
    }
  }

  py::object obj_;
  std::string name_;
  PyFieldRegistry registry_;
  std::shared_ptr<KeepAlive> keep_;
  py::object pending_;
  bool has_save_ = false;
  bool has_restore_ = false;
  bool rollback_ = false;
  bool has_write_restart_ = false;
  bool has_read_restart_ = false;
  bool restart_form_a_ = false;
  bool has_save_blob_ = false;
  bool has_load_blob_ = false;
  bool restart_form_b_ = false;
  std::uint64_t capabilities_ = 0;
};

}  // namespace pfuse_py

namespace pfuse_py {

/// fuse.Session: owns ONE copy of the graph and everything derived from it (the copy
/// matters -- fuse::Runner holds const CouplingGraph& for its whole life, so a session that
/// aliased the caller's Python object would dangle the moment that object was rebound; same
/// reasoning as upstream's own soma.Session).
class Session {
 public:
  /// `backend` selects the mesh backend (docs/dev/python-surface.md, "The native mesh
  /// backend"): "serial" (default, fuse::SerialMeshBackend -- "generated:line:N"/
  /// "generated:box:NxMxP" only) or "native" (fuse::native::NativeMeshBackend --
  /// every fuse::native generator plus a file read through native_mesh_io.hpp). `rank`/
  /// `num_ranks` are NativeMeshBackend's own construction parameters (plain ints, the same
  /// ABI-stable-handle convention `RunnerConfig::base_communicator` uses): with MPI
  /// (`mpi4py.MPI.COMM_WORLD.Get_rank()`/`.Get_size()`) they are this process's real
  /// placement; without it, a single process may still ask for any `(rank, num_ranks)` view
  /// of a distributed generator, exactly as `force_distributed_nodal_remap` lets a tier-0
  /// build exercise the distributed remap path. Ignored (and refused if not left at their
  /// defaults) for `backend="serial"`, which has no concept of rank.
  explicit Session(const fuse::CouplingGraph& graph, std::string backend = "serial", int rank = 0,
                   int num_ranks = 1) {
    graph_obj_ = py::cast(fuse::CouplingGraph(graph));  // an explicit copy -- see class comment
    registry_obj_ = py::cast(PyFieldRegistry{});
    registry().set_graph(&this->graph());
    if (backend == "serial") {
      if (rank != 0 || num_ranks != 1) {
        FUSE_THROW(fuse::InvalidArgument,
                  "Session: rank/num_ranks only apply to backend='native'; backend='serial' "
                  "has no concept of rank");
      }
      backend_ = std::make_unique<fuse::SerialMeshBackend>();
    } else if (backend == "native") {
      if (num_ranks < 1 || rank < 0 || rank >= num_ranks) {
        FUSE_THROW(fuse::InvalidArgument,
                  "Session: num_ranks must be >= 1 and 0 <= rank < num_ranks, got rank={}, "
                  "num_ranks={}",
                  rank, num_ranks);
      }
      auto native = std::make_unique<fuse::native::NativeMeshBackend>(rank, num_ranks);
      native_backend_ = native.get();
      backend_ = std::move(native);
    } else {
      FUSE_THROW(fuse::InvalidArgument,
                "Session: backend must be 'serial' or 'native', got '{}'", backend);
    }
  }

  fuse::CouplingGraph& graph() { return graph_obj_.cast<fuse::CouplingGraph&>(); }
  PyFieldRegistry& registry() { return registry_obj_.cast<PyFieldRegistry&>(); }
  [[nodiscard]] py::object graph_object() const { return graph_obj_; }

  void add_component(py::object obj) {
    if (initialized_) {
      FUSE_THROW(fuse::InvalidArgument, "Session.add_component: the session is already initialized");
    }
    if (!py::isinstance<PyComponentBase>(obj)) {
      FUSE_THROW(fuse::InvalidArgument,
                "Session.add_component: expected a pfuse.Component subclass instance, got {}",
                py::str(py::type::of(obj).attr("__name__")).cast<std::string>());
    }
    const std::string name = obj.cast<PyComponentBase&>().name();
    if (!graph().find_component(name).has_value()) {
      FUSE_THROW(fuse::InvalidArgument,
                "Session.add_component: the graph declares no component named '{}'", name);
    }
    auto owned = std::make_unique<ForwardingComponent>(std::move(obj), name, registry());
    ForwardingComponent* raw = owned.get();
    try {
      components_.add(std::move(owned));
    } catch (const std::invalid_argument& e) {
      FUSE_THROW(fuse::InvalidArgument, "Session.add_component: {}", e.what());
    }
    forwarders_.push_back(raw);
  }

  void initialize(const fuse::RunnerConfig& config) {
    if (initialized_) FUSE_THROW(fuse::InvalidArgument, "Session.initialize: already initialized");
    fuse::CouplingGraph& g = graph();

    for (std::uint32_t i = 0; i < g.mesh_count(); ++i) {
      const fuse::MeshId mid{i};
      const auto r = backend_->load(g.mesh(mid));
      if (!r.ok()) pfuse_py::raise_for(r);
      // fuse::native::NativeMeshBackend's own doc comment on register_default_placements():
      // unlike SerialMeshBackend (always one implicit decomposition), a native mesh has no
      // placement at all until one is registered -- make_region_sizes() below refuses
      // E-MESH-PLACEMENT without this. "Most callers" use load(decl, graph), which does both
      // in one call; this loop calls load(decl) through the abstract MeshBackend& (shared
      // with the serial backend, which has no such second step), so the native-only
      // placement step is a second call here instead.
      if (native_backend_ != nullptr) {
        const auto rp = native_backend_->register_default_placements(g, mid);
        if (!rp.ok()) pfuse_py::raise_for(rp);
      }
    }

    fuse::LoweringResult lowered{fuse::OperatorDAG{}, fuse::Diagnostics{}};
    fuse::ScheduleResult scheduled;
    fuse::Diagnostics validation;
    {
      py::gil_scoped_release release;
      validation = fuse::validate(g);
      if (!validation.has_errors()) {
        lowered = fuse::lower(g);
        if (lowered.ok()) {
          const fuse::ClockSet clocks{g};
          scheduled = fuse::schedule(g, lowered.dag, clocks,
                                     fuse::make_region_sizes(g, lowered.dag, *backend_));
        }
      }
    }
    if (validation.has_errors()) {
      raise_validation_failure("Session.initialize: the graph does not validate",
                               py::cast(validation));
    }
    if (!lowered.ok()) {
      raise_validation_failure("Session.initialize: the graph does not lower",
                               py::cast(lowered.diags));
    }
    if (!scheduled.ok()) {
      raise_validation_failure("Session.initialize: the graph does not schedule",
                               py::cast(scheduled.diags));
    }
    dag_ = std::move(lowered.dag);
    plan_ = std::move(scheduled.plan);

    // Component::register_fields(): calls into Python, so the GIL is held; a raising
    // component is re-raised verbatim below via rethrow_pending().
    for (fuse::Component& c : components_) {
      const auto r = c.register_fields(registry().raw(), g);
      if (!r.ok()) {
        rethrow_pending();
        pfuse_py::raise_for(r);
      }
    }

    runner_ = std::make_unique<fuse::Runner>(g, dag_, plan_, *backend_);
    fuse::Result<void> r = fuse::Result<void>::success();
    {
      py::gil_scoped_release release;
      r = runner_->initialize(components_, registry().raw(), config);
    }
    if (!r.ok()) {
      runner_.reset();
      rethrow_pending();
      pfuse_py::raise_for(r);
    }
    config_ = config;
    initialized_ = true;
  }

  void run_period() {
    require_initialized("run_period");
    fuse::Result<void> r = fuse::Result<void>::success();
    {
      py::gil_scoped_release release;
      r = runner_->run_period(components_);
    }
    if (!r.ok()) {
      rethrow_pending();
      pfuse_py::raise_for(r);
    }
  }

  void run(std::int64_t periods) {
    require_initialized("run");
    fuse::Result<void> r = fuse::Result<void>::success();
    {
      py::gil_scoped_release release;
      r = runner_->run(components_, periods);
    }
    if (!r.ok()) {
      rethrow_pending();
      pfuse_py::raise_for(r);
    }
  }

  [[nodiscard]] const fuse::RunStats& stats() const {
    require_initialized_const("stats");
    return runner_->stats();
  }
  [[nodiscard]] const fuse::ExecutionPlan& plan() const { return plan_; }
  [[nodiscard]] const std::vector<fuse::IterationStats>& iteration_stats() const {
    require_initialized_const("iteration_stats");
    return runner_->iteration_stats();
  }

  /// The period counter run()/run_period() advance (fuse::Runner::current_period_index()).
  /// A non-collective restore_restart_point() already resumes this from the point's own
  /// recorded @period_index (fuse::restore_restart_point()'s own job); a collective restore
  /// does not, because a collective point carries no @period_index to resume from (see
  /// restore_restart_point()'s own comment) -- read this before writing to record the
  /// value, and call set_current_period_index() after a collective restore to put it back,
  /// so the first post-restore run_period() computes the SAME StepContext times an
  /// uninterrupted run would have (docs/user/python.md, "Restart to disk").
  [[nodiscard]] std::int64_t current_period_index() const {
    require_initialized_const("current_period_index");
    return runner_->current_period_index();
  }

  /// The write side of current_period_index() above. A caller error to call this after any
  /// run_period()/run() has already advanced this Runner past period 0 for a reason other
  /// than restoring -- not checked here, exactly as fuse::Runner::set_current_period_index()
  /// itself documents.
  void set_current_period_index(std::int64_t period_index) {
    require_initialized("set_current_period_index");
    runner_->set_current_period_index(period_index);
  }

  /// Writes a restart point at the Runner's CURRENT state (docs/user/restart.md,
  /// docs/dev/python-surface.md "Restart"). `time`/`period_index` are the point's own recorded
  /// clock, exactly fuse::write_restart_point()'s own parameters -- a caller resuming from this
  /// point passes them back through run()/run_period() bookkeeping itself; pfuse does not track
  /// a period counter on the caller's behalf. `layout` is a pfuse.FileLayout; `point_label` is
  /// required (and only meaningful) for FileLayout.GrowingFile.
  ///
  /// `collective`, when true, writes through
  /// fuse::restart_io::create_restart_point_collective() over RunnerConfig.base_communicator
  /// (refused if that is unset, or if this build has no MPI) -- every rank of that
  /// communicator must call this together with identical arguments. MEASURED DIRECTLY: the
  /// collective writer refuses EVERY scalar (E-RESTART-COLLECTIVE-SCALAR-UNSUPPORTED,
  /// docs/dev/restart.md "Collective writer scope"), and fuse::write_restart_point()'s own
  /// orchestration ALWAYS writes `time`/`period_index` as scalars before touching a single
  /// field -- so the high-level orchestration function cannot be called collectively AT ALL,
  /// for any caller, C++ or Python. The collective path below therefore calls the lower-level
  /// Runner::write_restart_fields() directly (fields and accelerator state only, the same
  /// pieces fuse::write_restart_point() delegates to it for), and `time`/`period_index` are
  /// NOT written to a collective point -- there is currently no way to, with the existing
  /// C++ API. A caller using collective=True must track the period itself; this is a gap in
  /// fuse's own restart design, not a pfuse limitation (docs/dev/restart.md records it).
  void write_restart_point(const std::string& path, const fuse::Rational& time,
                           std::int64_t period_index, fuse::restart_io::FileLayout layout,
                           const std::string& point_label, bool collective) {
    require_initialized("write_restart_point");
#if PFUSE_HAVE_RESTART_IO
    fuse::restart_io::Provenance prov;
    prov.format_version = fuse::restart_io::kFormatVersion;
    prov.fuse_version = FUSE_VERSION_STRING;
    prov.descriptor_hash = fuse::restart_descriptor_hash(graph());
    prov.written_by_rank_count = current_rank_count();
    prov.mesh_checksum = 0;  // v1: no mesh-backed provenance, matching the C++ dn_heat/
                            // Brusselator tests' own mesh_checksum=0 sentinel (docs/dev/
                            // restart.md, "Mesh and provenance replication").

    using PointWriterResult = fuse::Result<std::unique_ptr<fuse::restart_io::PointWriter>>;
    PointWriterResult pw = [&]() -> PointWriterResult {
      if (collective) {
#if FUSE_HAVE_MPI
        if (!config_.base_communicator.has_value()) {
          FUSE_THROW(fuse::InvalidArgument,
                    "Session.write_restart_point: collective=True needs "
                    "RunnerConfig.base_communicator to have been set at initialize()");
        }
        return fuse::restart_io::create_restart_point_collective(
            layout, path, prov, *config_.base_communicator, point_label);
#else
        FUSE_THROW(fuse::NotImplemented,
                  "Session.write_restart_point: collective=True needs an MPI-enabled build "
                  "of FUSE (FUSE_ENABLE_MPI=ON); this build has none");
#endif
      }
      return fuse::restart_io::create_restart_point(layout, path, prov, point_label);
    }();
    if (!pw.ok()) pfuse_py::raise_for(pw);

    // write_restart_point() calls back into every Form-A component's own write_restart()
    // (ForwardingComponent, above), so the GIL stays held throughout -- unlike run()/
    // run_period(), which release it for the whole instruction-stream walk.
    const fuse::Result<void> r =
        collective
            ? runner_->write_restart_fields(pw.value()->writer(), components_)
            : fuse::write_restart_point(*runner_, components_, pw.value()->writer(), time,
                                       period_index);
    if (!r.ok()) {
      rethrow_pending();
      pfuse_py::raise_for(r);
    }
    if (collective) {
      // write_restart_fields() does not call finish_point() (fuse::write_restart_point()'s
      // own job, which only runs on the non-collective path above); do it here instead.
      const fuse::Result<void> finish_fields = pw.value()->writer().finish_point();
      if (!finish_fields.ok()) pfuse_py::raise_for(finish_fields);
    }
    const fuse::Result<void> f = pw.value()->finish();
    if (!f.ok()) pfuse_py::raise_for(f);
#else
    (void)path; (void)time; (void)period_index; (void)layout; (void)point_label; (void)collective;
    FUSE_THROW(fuse::NotImplemented,
              "Session.write_restart_point: this build of pfuse has no restart support "
              "(FUSE_ENABLE_HDF5=OFF)");
#endif
  }

  /// The read-back counterpart. Checks the point's provenance against the CURRENT graph
  /// (descriptor hash) and rank count (Form-B-only rank-count refusal) before restoring fields
  /// -- the two checks docs/dev/restart.md calls "the caller's own job" (fuse::
  /// check_restart_descriptor_hash()/check_restart_rank_count()), run here so a Python caller
  /// never has to call them separately. Returns (time, period_index, any_accelerator_reset);
  /// for a point written with `collective=True` (which carries no scalars -- see
  /// write_restart_point()'s own comment), `time`/`period_index` are `None` and the caller's
  /// own job to track, exactly as on the write side.
  py::tuple restore_restart_point(const std::string& path, fuse::restart_io::FileLayout layout,
                                  const std::string& point_label,
                                  bool allow_accelerator_reset_on_mismatch, bool collective) {
    require_initialized("restore_restart_point");
#if PFUSE_HAVE_RESTART_IO
    fuse::Result<std::unique_ptr<fuse::restart_io::PointReader>> pr =
        fuse::restart_io::open_restart_point(layout, path, point_label);
    if (!pr.ok()) pfuse_py::raise_for(pr);

    const fuse::Result<void> hash_check =
        fuse::restart_io::check_restart_descriptor_hash(graph(), pr.value()->provenance());
    if (!hash_check.ok()) pfuse_py::raise_for(hash_check);
    const fuse::Result<void> rank_check = fuse::check_restart_rank_count(
        components_, pr.value()->provenance().written_by_rank_count, current_rank_count());
    if (!rank_check.ok()) pfuse_py::raise_for(rank_check);

    bool any_reset = false;
    if (collective) {
      const fuse::Result<void> r = runner_->restore_restart_fields(
          pr.value()->reader(), components_, allow_accelerator_reset_on_mismatch, any_reset);
      if (!r.ok()) {
        rethrow_pending();
        pfuse_py::raise_for(r);
      }
      return py::make_tuple(py::none(), py::none(), any_reset);
    }
    fuse::Rational out_time;
    std::int64_t out_period_index = 0;
    const fuse::Result<void> r = fuse::restore_restart_point(
        *runner_, components_, pr.value()->reader(), allow_accelerator_reset_on_mismatch,
        any_reset, out_time, out_period_index);
    if (!r.ok()) {
      rethrow_pending();
      pfuse_py::raise_for(r);
    }
    return py::make_tuple(out_time, out_period_index, any_reset);
#else
    (void)path; (void)layout; (void)point_label; (void)allow_accelerator_reset_on_mismatch;
    (void)collective;
    FUSE_THROW(fuse::NotImplemented,
              "Session.restore_restart_point: this build of pfuse has no restart support "
              "(FUSE_ENABLE_HDF5=OFF)");
#endif
  }

 private:
#if PFUSE_HAVE_RESTART_IO
  [[nodiscard]] std::uint32_t current_rank_count() const {
    std::uint32_t count = 1;
#if FUSE_HAVE_MPI
    if (config_.base_communicator.has_value()) {
      const MPI_Comm comm = MPI_Comm_f2c(static_cast<MPI_Fint>(*config_.base_communicator));
      int size = 1;
      if (comm != MPI_COMM_NULL && MPI_Comm_size(comm, &size) == MPI_SUCCESS) {
        count = static_cast<std::uint32_t>(size);
      }
    }
#endif
    return count;
  }
#endif

  void require_initialized(const char* what) {
    if (!initialized_) FUSE_THROW(fuse::InvalidArgument, "Session.{}: not yet initialized", what);
  }
  void require_initialized_const(const char* what) const {
    if (!initialized_) FUSE_THROW(fuse::InvalidArgument, "Session.{}: not yet initialized", what);
  }

  void rethrow_pending() {
    for (ForwardingComponent* f : forwarders_) {
      if (f->has_pending()) f->rethrow_pending();
    }
  }

  std::unique_ptr<fuse::MeshBackend> backend_;
  // Non-owning alias of backend_ when it holds a NativeMeshBackend, nullptr otherwise --
  // register_default_placements() is NativeMeshBackend's own method, not part of the
  // abstract MeshBackend interface backend_ is held through.
  fuse::native::NativeMeshBackend* native_backend_ = nullptr;
  py::object graph_obj_;
  py::object registry_obj_;
  fuse::OperatorDAG dag_;
  fuse::ExecutionPlan plan_;
  fuse::ComponentSet components_;
  std::vector<ForwardingComponent*> forwarders_;
  std::unique_ptr<fuse::Runner> runner_;
  fuse::RunnerConfig config_;
  bool initialized_ = false;
};

void bind_component(py::module_& m) {
  // fuse::k* bit constants (fuse/model/capabilities.hpp), for a Python Component subclass
  // that wants to declare CAPABILITIES explicitly (docs/dev/python-surface.md, "Components
  // implemented in Python"). CAP_RESIDUAL/CAP_LINEARIZATION are exposed so the REFUSAL that
  // claiming them triggers (ForwardingComponent::compute_capabilities(), above) has
  // something concrete to construct from -- not so a Python author can set them and
  // succeed.
  m.attr("CAP_ROLLBACK") = py::int_(fuse::kCapabilityRollback);
  m.attr("CAP_HIDDEN_STATE") = py::int_(fuse::kCapabilityHiddenState);
  m.attr("CAP_RESIDUAL") = py::int_(fuse::kCapabilityResidual);
  m.attr("CAP_LINEARIZATION") = py::int_(fuse::kCapabilityLinearization);
  // Restart capability bits, inferred (never claimed) from write_restart/read_restart and
  // save_restart_blob/load_restart_blob -- the same hasattr pattern CAP_ROLLBACK's own
  // inference uses -- exposed for introspection (component.capabilities() & CAP_RESTART_FORM_A).
  m.attr("CAP_RESTART_FORM_A") = py::int_(fuse::kCapabilityRestartFormA);
  m.attr("CAP_RESTART_FORM_B") = py::int_(fuse::kCapabilityRestartFormB);

  py::class_<fuse::StepContext>(m, "StepContext")
      .def_readonly("t_begin", &fuse::StepContext::t_begin)
      .def_readonly("t_end", &fuse::StepContext::t_end)
      .def_readonly("step", &fuse::StepContext::step)
      .def_readonly("iteration", &fuse::StepContext::iteration)
      .def("dt", &fuse::StepContext::dt)
      .def_property_readonly("valid", &fuse::StepContext::valid)
      .def("__repr__", [](const fuse::StepContext& c) {
        return "StepContext(t_begin=" + c.t_begin.to_string() + ", t_end=" +
               c.t_end.to_string() + ", step=" + std::to_string(c.step) + ")";
      });

  py::class_<PyComponentBase>(m, "Component",
      "The Python-facing peer-component base class (docs/dev/python-surface.md).")
      .def(py::init<std::string>(), py::arg("name"))
      .def_property_readonly("name", &PyComponentBase::name)
      .def("register_fields",
          [](PyComponentBase&, py::object, py::object) -> void {
            throw py::type_error(
                "Component.register_fields() must be overridden by the subclass; the base "
                "class refuses to pretend it has storage to bind.");
          })
      .def("advance",
          [](PyComponentBase&, py::object) -> void {
            throw py::type_error(
                "Component.advance() must be overridden by the subclass; the base class "
                "refuses to silently no-op a coupling step.");
          })
      .def("__repr__", [](const PyComponentBase& c) {
        return "Component('" + c.name() + "')";
      });

  py::class_<fuse::RunnerConfig>(m, "RunnerConfig",
      "fuse::RunnerConfig. base_communicator/force_this_process are bound as the same "
      "MPI_Comm_c2f integer handle the C++ API uses (pass mpi4py.MPI.COMM_WORLD.py2f()); "
      "transport_setup (a C++ std::function hook with no Python-meaningful signature) and "
      "accumulation_type/execution_space (device-only, out of scope for pfuse v1) are not "
      "bound -- docs/dev/python-surface.md.")
      .def(py::init([](std::string transport, bool check_conservation,
                       double conservation_tolerance, bool abort_on_violation,
                       bool abort_on_nonconvergence, bool force_distributed_nodal_remap,
                       std::optional<int> base_communicator,
                       std::optional<int> force_this_process) {
             fuse::RunnerConfig c{};
             c.transport = std::move(transport);
             c.check_conservation = check_conservation;
             c.conservation_tolerance = conservation_tolerance;
             c.abort_on_violation = abort_on_violation;
             c.abort_on_nonconvergence = abort_on_nonconvergence;
             c.force_distributed_nodal_remap = force_distributed_nodal_remap;
             c.base_communicator = base_communicator;
             c.force_this_process = force_this_process;
             return c;
           }),
           py::arg("transport") = "copy", py::arg("check_conservation") = true,
           py::arg("conservation_tolerance") = 1e-12, py::arg("abort_on_violation") = false,
           py::arg("abort_on_nonconvergence") = false,
           py::arg("force_distributed_nodal_remap") = false,
           py::arg("base_communicator") = py::none(), py::arg("force_this_process") = py::none())
      .def_readwrite("transport", &fuse::RunnerConfig::transport)
      .def_readwrite("check_conservation", &fuse::RunnerConfig::check_conservation)
      .def_readwrite("conservation_tolerance", &fuse::RunnerConfig::conservation_tolerance)
      .def_readwrite("abort_on_violation", &fuse::RunnerConfig::abort_on_violation)
      .def_readwrite("abort_on_nonconvergence", &fuse::RunnerConfig::abort_on_nonconvergence)
      .def_readwrite("force_distributed_nodal_remap",
                     &fuse::RunnerConfig::force_distributed_nodal_remap)
      .def_readwrite("base_communicator", &fuse::RunnerConfig::base_communicator,
                     "MPI_Comm_c2f() of a communicator spanning every rank of every component "
                     "(mpi4py.MPI.COMM_WORLD.py2f() under spec Section 6 mode 1, the only mode "
                     "pfuse implements); set together with transport='mpi' to make a Transport "
                     "actually redistribute across a multi-process pfuse run. Requires an "
                     "MPI-enabled build (FUSE_ENABLE_MPI=ON); refused at initialize() otherwise "
                     "(E-RT-TRANSPORT-NOMPI).")
      .def_readwrite("force_this_process", &fuse::RunnerConfig::force_this_process,
                     "Overrides the rank Session derives from base_communicator; a tier-0 "
                     "(no-MPI) build's own way to exercise per-rank hosting with no real "
                     "communicator.");

  py::class_<fuse::RunStats>(m, "RunStats")
      .def_readonly("periods", &fuse::RunStats::periods)
      .def_readonly("instructions_executed", &fuse::RunStats::instructions_executed)
      .def_readonly("conservation_checks", &fuse::RunStats::conservation_checks)
      .def_readonly("conservation_violations", &fuse::RunStats::conservation_violations)
      .def_readonly("worst_conservation_error", &fuse::RunStats::worst_conservation_error)
      .def_readonly("total_iterations", &fuse::RunStats::total_iterations)
      .def_readonly("windows_not_converged", &fuse::RunStats::windows_not_converged)
      .def_readonly("remap_weight_builds", &fuse::RunStats::remap_weight_builds)
      .def_readonly("remap_weight_nonzeros", &fuse::RunStats::remap_weight_nonzeros)
      .def_readonly("checkpoint_verifications", &fuse::RunStats::checkpoint_verifications)
      .def_readonly("epochs_reconciled", &fuse::RunStats::epochs_reconciled)
      .def("__repr__", [](const fuse::RunStats& s) {
        return "RunStats(periods=" + std::to_string(s.periods) + ", total_iterations=" +
               std::to_string(s.total_iterations) + ")";
      });

  py::class_<fuse::IterationStats>(m, "IterationStats")
      .def_readonly("iterations", &fuse::IterationStats::iterations)
      .def_readonly("converged", &fuse::IterationStats::converged)
      .def_readonly("residual_history", &fuse::IterationStats::residual_history);

  py::class_<Session>(m, "Session",
      "Owns one copy of the graph plus everything derived from it, and drives fuse::Runner "
      "(docs/dev/python-surface.md).")
      .def(py::init<const fuse::CouplingGraph&, std::string, int, int>(), py::arg("graph"),
          py::arg("backend") = "serial", py::arg("rank") = 0, py::arg("num_ranks") = 1)
      .def("add_component", &Session::add_component, py::arg("component"))
      .def("initialize",
          [](Session& s, std::optional<fuse::RunnerConfig> cfg) {
            s.initialize(cfg.value_or(fuse::RunnerConfig{}));
          },
          py::arg("config") = py::none())
      .def("run_period", &Session::run_period)
      .def("run", &Session::run, py::arg("periods"))
      .def("write_restart_point", &Session::write_restart_point, py::arg("path"),
          py::arg("time"), py::arg("period_index"),
          py::arg("layout") = fuse::restart_io::FileLayout::SeparateMeshAndPoints,
          py::arg("point_label") = "", py::arg("collective") = false,
          "Writes a restart point (docs/user/restart.md). time accepts anything "
          "pfuse.rational() does (int, str such as '1/3', fractions.Fraction, or a "
          "pfuse.Rational); a float is refused, like every other exact-time argument in pfuse. "
          "collective=True writes through the MPI collective writer over "
          "RunnerConfig.base_communicator (float64/int64 FIELDS only, "
          "FileLayout.SeparateMeshAndPoints only -- docs/dev/restart.md, 'Collective writer "
          "scope'); time/period_index are NOT written in that case -- the collective writer "
          "refuses every scalar, with no exception for the point's own clock, so track the "
          "period yourself when using collective=True (docs/user/restart.md).")
      .def("restore_restart_point", &Session::restore_restart_point, py::arg("path"),
          py::arg("layout") = fuse::restart_io::FileLayout::SeparateMeshAndPoints,
          py::arg("point_label") = "", py::arg("allow_accelerator_reset_on_mismatch") = false,
          py::arg("collective") = false,
          "Restores a restart point written by write_restart_point() (or by a native C++ "
          "writer, over the same graph) into this Session's current components and Runner "
          "state. Returns (time, period_index, any_accelerator_reset) as a "
          "(pfuse.Rational | None, int | None, bool) tuple -- None/None when collective=True, "
          "matching that a collective point carries no scalars at all. Checked before any "
          "field is touched: the file's format version (open_restart_point()'s own refusal), "
          "its descriptor hash against this Session's graph (E-RESTART-DESCRIPTOR-HASH), and "
          "its rank count against this run's (E-RESTART-FORMB-ONLY-RANK-CHANGE when a "
          "Form-B-only component disagrees). Restoring at the SAME rank count reproduces "
          "every Form-A field bit for bit (docs/user/restart.md); at a DIFFERENT rank count, "
          "a component's own numerics may legitimately differ at the order of the solve's "
          "own floating-point tolerance (the reduction-order rule docs/user/restart.md "
          "states), never bit for bit. `collective` must match whatever write_restart_point() "
          "used to create this point.")
      .def_property_readonly("graph", &Session::graph_object)
      .def_property_readonly("stats", &Session::stats, py::return_value_policy::reference_internal)
      .def_property_readonly("plan", &Session::plan, py::return_value_policy::reference_internal)
      .def_property_readonly("iteration_stats", &Session::iteration_stats,
                             py::return_value_policy::reference_internal)
      .def_property_readonly("current_period_index", &Session::current_period_index,
          "The period counter run()/run_period() advance. A non-collective "
          "restore_restart_point() already resumes this from the point's own recorded "
          "period_index; after a collective restore (which carries no period_index -- "
          "docs/dev/restart.md, 'Collective writer scope') a caller that tracked its own "
          "period index must call set_current_period_index() to put it back before the "
          "next run()/run_period(), so step times resume where the point was taken rather "
          "than from zero.")
      .def("set_current_period_index", &Session::set_current_period_index,
          py::arg("period_index"),
          "Resumes the Runner's own clock at period_index, so the NEXT run()/run_period() "
          "computes the SAME step times an uninterrupted run would have at that period. "
          "Only meaningful before the first post-restore run()/run_period() call; a caller "
          "error afterward, not checked here (the same way restore_restart_point() itself "
          "calls this for the non-collective case -- use this method directly only to "
          "complete a collective restore, which has no period_index of its own to resume "
          "from).");
}

}  // namespace pfuse_py
