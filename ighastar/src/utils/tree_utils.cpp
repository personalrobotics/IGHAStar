// Implementation of tree_utils::export_search_tree and the trajectory library.
// Included from ighastar.cpp (same TU as the environment Node type) so we do
// not re-include environment headers or duplicate symbols like calc_hash.
// Do not compile this file as a separate translation unit.

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

#include <pybind11/numpy.h>

#include "utils/sampling_utils.h"

namespace tree_utils {

// A node's flags (NodeCleared: pusht_multi's cleared Ts, one per T), for the export and the warm-start loader.
// Other environments' nodes have none (NodeCleared<0>).
template <class N> struct NFlagsOf;
template <int NF> struct NFlagsOf<NodeT<NF>> { static constexpr int value = NF; };
template <int NF> struct Flags {
  static void get(const NodeCleared<NF> &n, uint8_t *out) {
    for (int k = 0; k < NF; ++k) out[k] = n.cleared[k];
  }
  static void add(NodeCleared<NF> &n, const uint8_t *in) {
    for (int k = 0; k < NF; ++k) n.cleared[k] = n.cleared[k] || in[k];
  }
};
template <> struct Flags<0> {
  static void get(const NodeCleared<0> &, uint8_t *) {}
  static void add(NodeCleared<0> &, const uint8_t *) {}
};
template <int NF> void get_flags(const NodeT<NF> &n, uint8_t *out) { Flags<NF>::get(n, out); }
template <int NF> void add_flags(NodeT<NF> &n, const uint8_t *in) { Flags<NF>::add(n, in); }
constexpr int kNodeFlags = NFlagsOf<Node>::value;

// shortcut: preemptively expanded vertices are exported as open, and their cached children (cached_succ) not at all;
// IGHA*'s post-search pass can end the best path at such a child, which the export then lacks, and a warm start
// re-expands those parents. Preemption is for real-time inference; the farms have not used it. Export cached children
// (with their own status) and their parents as expanded if trees from preemptive searches are ever saved or labelled.
std::shared_ptr<SearchTree> export_search_tree(
    const igha::unordered_set<std::shared_ptr<Node>> &Seen, const OpenQueue &Q_v,
    const igha::unordered_set<std::shared_ptr<Node>> &inactive_Q_v,
    const std::vector<std::shared_ptr<Node>> &pruned,
    const std::vector<std::vector<std::shared_ptr<Node>>> &best_path_list,
    const std::vector<std::shared_ptr<Node>> &best_path, float best_cost,
    int timesteps, int expansion_counter, int expansion_limit, bool success) {
  auto tree = std::make_shared<SearchTree>();
  std::unordered_map<const Node *, int64_t> index;
  std::vector<std::shared_ptr<Node>> nodes;
  auto add = [&](const std::shared_ptr<Node> &node, int8_t node_status) {
    if (!node) {
      return;
    }
    auto [it, inserted] = index.emplace(node.get(), nodes.size());
    if (inserted) {
      nodes.push_back(node);
      tree->status.push_back(node_status);
    } else if (node_status == SearchTree::Solution ||
               (tree->status[it->second] != SearchTree::Solution &&
                node_status < tree->status[it->second])) {
      // A reused goal already has expand_index >= 0, and the parent walk
      // marks ancestors Expanded. Solution stays Solution.
      tree->status[it->second] = node_status;
    }
  };
  for (const auto &node : Seen) {
    add(node, node->expand_index >= 0 ? SearchTree::Expanded
                                      : SearchTree::Open);
  }
  for (const auto &path : best_path_list) {
    if (!path.empty()) {
      add(path.front(), SearchTree::Solution);
    }
  }
  for (const auto &node : heap_container(Q_v)) {
    add(node, node->active ? SearchTree::Open : SearchTree::Inactive);
  }
  for (const auto &node : inactive_Q_v) {
    add(node, SearchTree::Inactive);
  }
  for (const auto &node : pruned) {
    add(node, SearchTree::Pruned);
  }
  for (size_t i = 0; i < nodes.size(); i++) {
    add(nodes[i]->parent, SearchTree::Expanded);
  }

  const int64_t N = static_cast<int64_t>(nodes.size());
  // PUSHT_SKIP_EDGES: poses and parents only. A 100-tick tree copies another
  // full edge per node, and that second copy does not fit at 600k expansions.
  // The exported edge length is then 0, so the edges, edge_controls and
  // intermediate_times getters see shapes that match their empty storage.
  const bool keep_edges = std::getenv("PUSHT_SKIP_EDGES") == nullptr;
  const int T = keep_edges ? timesteps : 0;
  tree->num_nodes = N;
  tree->timesteps = T;
  tree->poses.resize(N * n_dims);
  tree->g.resize(N);
  tree->f.resize(N);
  tree->f_ada.resize(N);
  tree->time.resize(N);
  tree->hash.resize(N);
  tree->parents.resize(N);
  tree->levels.resize(N);
  tree->time_direction.resize(N);
  tree->discover_index.resize(N);
  tree->expand_index.resize(N);
  tree->has_edge.assign(N, 0);
  tree->has_times.assign(N, 0);
  tree->has_controls.assign(N, 0);
  tree->n_flags = kNodeFlags;
  tree->cleared.assign(static_cast<size_t>(N) * kNodeFlags, 0);
  const size_t edge_n = static_cast<size_t>(N) * T;
  tree->edges.assign(edge_n * n_dims, 0.f);
  tree->edge_controls.assign(edge_n * n_cont, 0.f);
  tree->intermediate_times.assign(edge_n, 0.f);
  for (int64_t i = 0; i < N; i++) {
    const Node &node = *nodes[i];
    std::copy(node.pose, node.pose + n_dims, tree->poses.begin() + i * n_dims);
    tree->g[i] = node.g;
    tree->f[i] = node.f;
    tree->f_ada[i] = node.f_ada;
    tree->time[i] = node.time;
    static_assert(sizeof(node.hash) == sizeof(tree->hash[i]), "hash is 8 bytes");
    std::memcpy(&tree->hash[i], &node.hash, sizeof(tree->hash[i]));
    tree->levels[i] = node.level;
    tree->time_direction[i] = node.time_direction;
    tree->discover_index[i] = node.discover_index;
    tree->expand_index[i] = node.expand_index;
    tree->parents[i] = node.parent ? index.at(node.parent.get()) : -1;
    const size_t row = static_cast<size_t>(i) * T;
    // The node stores a backward edge flipped. Parent-to-vertex order is the
    // generator order, which is also the control order, so flip poses and
    // clocks back together.
    const bool backward = node.time_direction < 0;
    if (node.parent && node.intermediate_poses && T > 0) {
      for (int t = 0; t < T; t++) {
        const int src = backward ? T - 1 - t : t;
        std::copy(node.intermediate_poses + src * n_dims,
                  node.intermediate_poses + (src + 1) * n_dims,
                  tree->edges.begin() + (row + static_cast<size_t>(t)) * n_dims);
      }
      tree->has_edge[i] = 1;
    }
    if (node.parent && node.intermediate_controls && T > 0) {  // also without edge states, so a re-saved warm start
      std::copy(node.intermediate_controls,                    // can still replay its loaded vertices
                node.intermediate_controls + T * n_cont,
                tree->edge_controls.begin() + row * n_cont);
      tree->has_controls[i] = 1;
    }
    get_flags(node, tree->cleared.data() + static_cast<size_t>(i) * kNodeFlags);
    if (node.intermediate_times && T > 0) {
      for (int t = 0; t < T; t++) {
        const int src = backward ? T - 1 - t : t;
        tree->intermediate_times[row + static_cast<size_t>(t)] =
            node.intermediate_times[src];
      }
      tree->has_times[i] = 1;
    }
  }
  tree->best_cost = best_cost;
  if (success && !best_path.empty()) {
    tree->best_index = index.at(best_path.front().get());
  }
  tree->expansions = expansion_counter;
  tree->budget_exhausted = expansion_counter >= expansion_limit;
  return tree;
}

namespace {

using FArr = py::array_t<float, py::array::c_style | py::array::forcecast>;
using IArr = py::array_t<int, py::array::c_style | py::array::forcecast>;
using U8Arr = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;

template <typename T>
py::array_t<T> copy_array(const std::vector<T> &src,
                          std::vector<py::ssize_t> shape) {
  py::ssize_t n = 1;
  for (py::ssize_t s : shape) {
    n *= s;
  }
  if (n != static_cast<py::ssize_t>(src.size())) {
    throw std::invalid_argument("trajectory array shape does not match its data");
  }
  py::array_t<T> out(shape);
  if (n > 0) {
    std::memcpy(out.mutable_data(), src.data(), sizeof(T) * src.size());
  }
  return out;
}

void append_vertex(const std::shared_ptr<Node> &node, int parent_index,
                   int timesteps, std::vector<float> &pose, std::vector<float> &g,
                   std::vector<float> &f, std::vector<int> &time_direction,
                   std::vector<int> &parent, std::vector<float> &inter,
                   std::vector<uint8_t> &has_inter, std::vector<float> &controls,
                   std::vector<uint8_t> &has_controls, std::vector<float> &clock,
                   std::vector<float> &inter_times,
                   std::vector<uint8_t> &has_times) {
  pose.insert(pose.end(), node->pose, node->pose + n_dims);
  g.push_back(node->g);
  clock.push_back(node->time);
  f.push_back(node->f);
  time_direction.push_back(node->time_direction);
  parent.push_back(parent_index);
  const int inter_n = timesteps > 0 ? timesteps * n_dims : 0;
  if (node->intermediate_poses != nullptr && inter_n > 0) {
    has_inter.push_back(1);
    inter.insert(inter.end(), node->intermediate_poses,
                 node->intermediate_poses + inter_n);
  } else {
    has_inter.push_back(0);
    inter.insert(inter.end(), inter_n, 0.f);
  }
  const int ctrl_n = timesteps > 0 ? timesteps * n_cont : 0;
  if (node->intermediate_controls != nullptr && ctrl_n > 0) {
    has_controls.push_back(1);
    controls.insert(controls.end(), node->intermediate_controls,
                    node->intermediate_controls + ctrl_n);
  } else {
    has_controls.push_back(0);
    controls.insert(controls.end(), ctrl_n, 0.f);
  }
  if (node->intermediate_times != nullptr && timesteps > 0) {
    has_times.push_back(1);
    inter_times.insert(inter_times.end(), node->intermediate_times,
                       node->intermediate_times + timesteps);
  } else {
    has_times.push_back(0);
    inter_times.insert(inter_times.end(), timesteps > 0 ? timesteps : 0, 0.f);
  }
}

void pack_side(py::dict &out, const char *prefix,
               const std::vector<std::shared_ptr<Node>> &nodes,
               const igha::unordered_map<const Node *, int> &path_index,
               int timesteps, bool require_parent) {
  const std::string p(prefix);
  const int n = static_cast<int>(nodes.size());
  std::vector<float> pose, g, f, inter, controls, clock, inter_times;
  std::vector<int> time_direction, parent;
  std::vector<uint8_t> has_inter, has_controls, has_times;
  pose.reserve(static_cast<size_t>(n) * n_dims);
  const int inter_n = timesteps > 0 ? timesteps * n_dims : 0;
  const int ctrl_n = timesteps > 0 ? timesteps * n_cont : 0;
  inter.reserve(static_cast<size_t>(n) * inter_n);
  controls.reserve(static_cast<size_t>(n) * ctrl_n);
  for (const auto &node : nodes) {
    int parent_index = -1;
    if (node->parent) {
      auto it = path_index.find(node->parent.get());
      if (it != path_index.end()) {
        parent_index = it->second;
      }
    }
    if (require_parent && parent_index < 0) {
      throw std::invalid_argument("child parent is not on the trajectory");
    }
    append_vertex(node, parent_index, timesteps, pose, g, f, time_direction,
                  parent, inter, has_inter, controls, has_controls, clock,
                  inter_times, has_times);
  }
  out[py::str(p + "_pose")] = copy_array<float>(pose, {n, n_dims});
  out[py::str(p + "_g")] = copy_array<float>(g, {n});
  out[py::str(p + "_time")] = copy_array<float>(clock, {n});
  out[py::str(p + "_f")] = copy_array<float>(f, {n});
  out[py::str(p + "_time_direction")] = copy_array<int>(time_direction, {n});
  out[py::str(p + "_parent_index")] = copy_array<int>(parent, {n});
  out[py::str(p + "_has_intermediates")] = copy_array<uint8_t>(has_inter, {n});
  out[py::str(p + "_has_controls")] = copy_array<uint8_t>(has_controls, {n});
  out[py::str(p + "_has_times")] = copy_array<uint8_t>(has_times, {n});
  if (timesteps > 0) {
    out[py::str(p + "_intermediate_times")] =
        copy_array<float>(inter_times, {n, timesteps});
  }
  if (inter_n > 0) {
    out[py::str(p + "_intermediate_poses")] =
        copy_array<float>(inter, {n, timesteps, n_dims});
  }
  if (ctrl_n > 0) {
    out[py::str(p + "_controls")] = copy_array<float>(controls, {n, ctrl_n});
  }
}

FArr field_f(const py::dict &d, const std::string &key) { return d[key.c_str()].cast<FArr>(); }

IArr field_i(const py::dict &d, const std::string &key) { return d[key.c_str()].cast<IArr>(); }

U8Arr field_u8(const py::dict &d, const std::string &key) {
  return d[key.c_str()].cast<U8Arr>();
}

std::shared_ptr<Node> rebuild_vertex(const float *pose, float g, float f,
                                     int time_direction, const float *inter,
                                     const float *controls,
                                     const std::shared_ptr<Node> &parent,
                                     Environment *env, int steps,
                                     const float *times, float time_in,
                                     bool time_is_set) {
  // Pass time_direction +1 so the constructor copies the stored buffers.
  // The saved time_direction is written after, or a backward node would be
  // reversed a second time. time_is_set keeps the stored arrival: the buffer
  // is already in stored order, so its last sample is not the arrival on a
  // backward edge.
  auto node = std::make_shared<Node>(
      pose, inter, parent, g, env->resolution, env->tolerance,
      env->division_factor, steps, env->local_controllability_radius,
      /*time_direction_=*/1, controls, times, time_in, time_is_set);
  node->time_direction = time_direction;
  // Without a saved arrival the constructor guessed it for a forward edge. A backward edge is stored arrival first.
  if (!time_is_set && time_direction < 0) {
    node->time = node->intermediate_times != nullptr ? node->intermediate_times[0] : -g;
  }
  node->f = f;
  // The library keeps no h_ada, so Adaptive IGHA* orders a replayed vertex by f, as IGHA* would.
  node->f_ada = f;
#ifdef IGHASTAR_RESTORE_NODE
  IGHASTAR_RESTORE_NODE(env, *node);
#endif
  return node;
}

MeetEdge geometric_meet_edge(Environment *env, const std::shared_ptr<Node> &source,
                            const std::shared_ptr<Node> &target) {
  MeetEdge edge;
  if (!env || !source || !target) {
    return edge;
  }
  // A geometric shortcut has no duration. g still pays the near-meet distance.
  // The clock stays on the source so the suffix can be rebased onto this query.
  edge.ok = true;
  edge.cost = env->compute_near_meet_distance(source->pose, target->pose);
  edge.arrival = source->time;
  const int steps = env->timesteps;
  if (steps <= 0) {
    return edge;
  }
  edge.poses.resize(static_cast<size_t>(steps) * n_dims);
  edge.times.assign(steps, source->time);
#ifdef IGHASTAR_MEET_ANGULAR_DIMS
  const std::vector<int> &angular = IGHASTAR_MEET_ANGULAR_DIMS(env);
#else
  static const std::vector<int> angular;
  (void)env;
#endif
  for (int t = 0; t < steps; ++t) {
    const float alpha =
        static_cast<float>(t + 1) / static_cast<float>(steps);
    sampling::interpolate_pose(source->pose, target->pose, alpha, n_dims,
                               angular,
                               edge.poses.data() + static_cast<size_t>(t) * n_dims);
  }
  return edge;
}

// solver: mpc is the only caller of realize_meet. An environment without that
// method stays on the geometric edge. The int/ellipsis pair picks the first
// overload when the method exists.
struct MeetLink {
  MeetEdge edge;
  bool from_parent = false;
};

// The edge that already reached u, hung off u->parent. A parentless u has no
// such edge, so the suffix stays under u via the interpolated shortcut.
MeetLink reuse_incoming_edge(Environment *env, const std::shared_ptr<Node> &u,
                             const std::shared_ptr<Node> &target) {
  MeetLink link;
  if (!u || !u->parent) {
    link.edge = geometric_meet_edge(env, u, target);
    return link;
  }
  link.from_parent = true;
  link.edge.ok = true;
  link.edge.cost = u->g - u->parent->g;
  link.edge.arrival = u->time;
  const int steps = env ? env->timesteps : 0;
  if (steps > 0 && u->intermediate_poses != nullptr) {
    const int n = steps * n_dims;
    link.edge.poses.assign(u->intermediate_poses, u->intermediate_poses + n);
  }
  if (steps > 0 && u->intermediate_controls != nullptr) {
    const int n = steps * n_cont;
    link.edge.controls.assign(u->intermediate_controls,
                              u->intermediate_controls + n);
  }
  if (steps > 0 && u->intermediate_times != nullptr) {
    link.edge.times.assign(u->intermediate_times, u->intermediate_times + steps);
  }
  return link;
}

template <typename Env>
auto connect_meet(Env *env, const std::shared_ptr<Node> &u,
                  const std::shared_ptr<Node> &target,
                  const std::vector<float> &conn, int)
    -> decltype(env->realize_meet(u, target, conn), MeetLink{}) {
  if (env->near_meet_.solver == MeetSolver::mpc) {
    MeetLink link;
    link.edge = env->realize_meet(u, target, conn);
    link.from_parent = true;
    return link;
  }
  return reuse_incoming_edge(env, u, target);
}

template <typename Env>
MeetLink connect_meet(Env *env, const std::shared_ptr<Node> &u,
                      const std::shared_ptr<Node> &target,
                      const std::vector<float> &, ...) {
  return reuse_incoming_edge(env, u, target);
}

} // namespace

Trajectory capture_trajectory(
    const std::vector<std::shared_ptr<Node>> &path,
    const igha::unordered_set<std::shared_ptr<Node>> &Seen,
    std::priority_queue<std::shared_ptr<Node>, std::vector<std::shared_ptr<Node>>,
                        NodePtrCompare>
        Q_v,
    const igha::unordered_set<std::shared_ptr<Node>> &inactive_Q_v) {
  Trajectory traj;
  traj.path = path;
  igha::unordered_set<std::shared_ptr<Node>> on_path(path.begin(), path.end());
  igha::unordered_set<std::shared_ptr<Node>> seen_child;
  auto consider = [&](const std::shared_ptr<Node> &node) {
    if (!node || !node->parent) {
      return;
    }
    if (on_path.find(node) != on_path.end()) {
      return;
    }
    if (on_path.find(node->parent) == on_path.end()) {
      return;
    }
    if (seen_child.find(node) != seen_child.end()) {
      return;
    }
    seen_child.insert(node);
    traj.children.push_back(node);
  };
  for (const auto &node : Seen) {
    consider(node);
  }
  while (!Q_v.empty()) {
    consider(Q_v.top());
    Q_v.pop();
  }
  for (const auto &node : inactive_Q_v) {
    consider(node);
  }
  return traj;
}

py::dict export_trajectory(const Trajectory &traj, int timesteps) {
  igha::unordered_map<const Node *, int> path_index;
  path_index.reserve(traj.path.size());
  for (size_t i = 0; i < traj.path.size(); ++i) {
    path_index.emplace(traj.path[i].get(), static_cast<int>(i));
  }
  py::dict out;
  out["n_dims"] = n_dims;
  out["n_cont"] = n_cont;
  out["timesteps"] = timesteps;
  pack_side(out, "path", traj.path, path_index, timesteps, false);
  pack_side(out, "child", traj.children, path_index, timesteps, true);
  if (static_cast<int>(traj.goal.size()) == n_dims) {
    out["goal_pose"] = copy_array<float>(traj.goal, {n_dims});
  }
  if (!traj.world.empty()) {
    out["world"] = copy_array<float>(
        traj.world, {static_cast<py::ssize_t>(traj.world.size())});
  }
  return out;
}

void index_path(Library &library, int traj_id) {
  const auto &path = library.trajs[traj_id].path;
  for (int i = 0; i < static_cast<int>(path.size()); ++i) {
    library.lcr[path[i]->LCR_index].push_back({traj_id, i});
  }
}

void index_library(Library &library) {
  library.lcr.clear();
  library.used.assign(library.trajs.size(), 0);
  for (int t = 0; t < static_cast<int>(library.trajs.size()); ++t) {
    index_path(library, t);
  }
}

void reset_library(Library &library) {
  std::fill(library.used.begin(), library.used.end(), 0);
}

Library import_trajectories(const py::list &items, Environment *env) {
  Library library;
  for (py::handle item : items) {
    py::dict d = item.cast<py::dict>();
    int steps = env->timesteps;
    if (d.contains("timesteps")) {
      const int saved = d["timesteps"].cast<int>();
#ifdef IGHASTAR_LIBRARY_TIMESTEPS_FROM_EXPORT
      if (saved < 0) {
        throw std::invalid_argument("trajectory timesteps must be non-negative");
      }
      // Keep this item's length. Do not write it onto env->timesteps: a later
      // item, or Succ, would then make the previous buffers look longer.
      steps = saved;
#else
      if (saved != env->timesteps) {
        throw std::invalid_argument(
            "trajectory timesteps do not match this environment");
      }
#endif
    }
    const int inter_n = steps > 0 ? steps * n_dims : 0;
    const int ctrl_n = steps > 0 ? steps * n_cont : 0;
    auto pose = field_f(d, "path_pose");
    auto g = field_f(d, "path_g");
    auto f = field_f(d, "path_f");
    auto time_direction = field_i(d, "path_time_direction");
    auto parent_arr = field_i(d, "path_parent_index");
    auto has_inter = field_u8(d, "path_has_intermediates");
    auto has_controls = field_u8(d, "path_has_controls");
    if (pose.ndim() != 2 || pose.shape(1) != n_dims) {
      throw std::invalid_argument("path_pose must have shape [N, n_dims]");
    }
    const int n = static_cast<int>(pose.shape(0));
    if (g.size() != n || f.size() != n || time_direction.size() != n ||
        parent_arr.size() != n || has_inter.size() != n ||
        has_controls.size() != n) {
      throw std::invalid_argument("path field lengths must match path_pose");
    }
    FArr inter, controls;
    const float *inter_base = nullptr;
    const float *ctrl_base = nullptr;
    if (inter_n > 0) {
      inter = field_f(d, "path_intermediate_poses");
      if (inter.ndim() != 3 || inter.shape(0) != n || inter.shape(1) != steps ||
          inter.shape(2) != n_dims) {
        throw std::invalid_argument(
            "path_intermediate_poses must have shape [N, timesteps, n_dims]");
      }
      inter_base = inter.data();
    }
    if (ctrl_n > 0) {
      controls = field_f(d, "path_controls");
      if (controls.ndim() != 2 || controls.shape(0) != n ||
          controls.shape(1) != ctrl_n) {
        throw std::invalid_argument(
            "path_controls must have shape [N, timesteps * n_cont]");
      }
      ctrl_base = controls.data();
    }
    FArr clock, step_times;
    U8Arr has_times;
    const float *clock_base = nullptr;
    const float *step_base = nullptr;
    if (d.contains("path_time")) {
      clock = field_f(d, "path_time");
      if (clock.size() != n) {
        throw std::invalid_argument("path_time length must match path_pose");
      }
      clock_base = clock.data();
    }
    if (d.contains("path_intermediate_times") && steps > 0) {
      step_times = field_f(d, "path_intermediate_times");
      has_times = field_u8(d, "path_has_times");
      if (step_times.ndim() != 2 || step_times.shape(0) != n ||
          step_times.shape(1) != steps || has_times.size() != n) {
        throw std::invalid_argument(
            "path_intermediate_times must have shape [N, timesteps]");
      }
      step_base = step_times.data();
    }
    std::vector<int> parent_index(n);
    int root = -1;
    for (int i = 0; i < n; ++i) {
      parent_index[i] = parent_arr.data()[i];
      if (parent_index[i] < 0) {
        if (root >= 0) {
          throw std::invalid_argument("trajectory has more than one root");
        }
        root = i;
      } else if (parent_index[i] >= n) {
        throw std::invalid_argument("path parent_index is outside the path");
      }
    }
    if (n > 0 && root < 0) {
      throw std::invalid_argument("trajectory has no root");
    }
    Trajectory traj;
    traj.path.resize(n);
    std::vector<char> built(n, 0);
    for (int placed = 0; placed < n; ++placed) {
      int next = -1;
      for (int i = 0; i < n; ++i) {
        if (built[i]) {
          continue;
        }
        if (parent_index[i] < 0 || built[parent_index[i]]) {
          next = i;
          break;
        }
      }
      if (next < 0) {
        throw std::invalid_argument("trajectory parent links are cyclic");
      }
      std::shared_ptr<Node> parent;
      if (parent_index[next] >= 0) {
        parent = traj.path[parent_index[next]];
      }
      const float *inter =
          (inter_base != nullptr && has_inter.data()[next])
              ? inter_base + static_cast<size_t>(next) * inter_n
              : nullptr;
      const float *controls =
          (ctrl_base != nullptr && has_controls.data()[next])
              ? ctrl_base + static_cast<size_t>(next) * ctrl_n
              : nullptr;
      const float *times =
          (step_base != nullptr && has_times.data()[next])
              ? step_base + static_cast<size_t>(next) * steps
              : nullptr;
      traj.path[next] = rebuild_vertex(
          pose.data() + static_cast<size_t>(next) * n_dims, g.data()[next],
          f.data()[next], time_direction.data()[next], inter, controls, parent,
          env, steps, times, clock_base ? clock_base[next] : 0.f,
          clock_base != nullptr);
      built[next] = 1;
    }
    auto child_pose = field_f(d, "child_pose");
    if (child_pose.ndim() != 2 || child_pose.shape(1) != n_dims) {
      throw std::invalid_argument("child_pose must have shape [N, n_dims]");
    }
    const int nc = static_cast<int>(child_pose.shape(0));
    auto child_g = field_f(d, "child_g");
    auto child_f = field_f(d, "child_f");
    auto child_time = field_i(d, "child_time_direction");
    auto child_parent = field_i(d, "child_parent_index");
    auto child_has_inter = field_u8(d, "child_has_intermediates");
    auto child_has_controls = field_u8(d, "child_has_controls");
    if (child_g.size() != nc || child_f.size() != nc || child_time.size() != nc ||
        child_parent.size() != nc || child_has_inter.size() != nc ||
        child_has_controls.size() != nc) {
      throw std::invalid_argument("child field lengths must match child_pose");
    }
    FArr child_inter, child_controls;
    const float *child_inter_base = nullptr;
    const float *child_ctrl_base = nullptr;
    if (inter_n > 0) {
      child_inter = field_f(d, "child_intermediate_poses");
      if (child_inter.ndim() != 3 || child_inter.shape(0) != nc ||
          child_inter.shape(1) != steps || child_inter.shape(2) != n_dims) {
        throw std::invalid_argument(
            "child_intermediate_poses must have shape [N, timesteps, n_dims]");
      }
      child_inter_base = child_inter.data();
    }
    if (ctrl_n > 0) {
      child_controls = field_f(d, "child_controls");
      if (child_controls.ndim() != 2 || child_controls.shape(0) != nc ||
          child_controls.shape(1) != ctrl_n) {
        throw std::invalid_argument(
            "child_controls must have shape [N, timesteps * n_cont]");
      }
      child_ctrl_base = child_controls.data();
    }
    FArr child_clock, child_step_times;
    U8Arr child_has_times;
    const float *child_clock_base = nullptr;
    const float *child_step_base = nullptr;
    if (d.contains("child_time")) {
      child_clock = field_f(d, "child_time");
      if (child_clock.size() != nc) {
        throw std::invalid_argument("child_time length must match child_pose");
      }
      child_clock_base = child_clock.data();
    }
    if (d.contains("child_intermediate_times") && steps > 0) {
      child_step_times = field_f(d, "child_intermediate_times");
      child_has_times = field_u8(d, "child_has_times");
      if (child_step_times.ndim() != 2 || child_step_times.shape(0) != nc ||
          child_step_times.shape(1) != steps ||
          child_has_times.size() != nc) {
        throw std::invalid_argument(
            "child_intermediate_times must have shape [N, timesteps]");
      }
      child_step_base = child_step_times.data();
    }
    traj.children.reserve(nc);
    for (int i = 0; i < nc; ++i) {
      const int p = child_parent.data()[i];
      if (p < 0 || p >= n) {
        throw std::invalid_argument("child parent_index is outside the path");
      }
      const float *inter =
          (child_inter_base != nullptr && child_has_inter.data()[i])
              ? child_inter_base + static_cast<size_t>(i) * inter_n
              : nullptr;
      const float *controls =
          (child_ctrl_base != nullptr && child_has_controls.data()[i])
              ? child_ctrl_base + static_cast<size_t>(i) * ctrl_n
              : nullptr;
      const float *times =
          (child_step_base != nullptr && child_has_times.data()[i])
              ? child_step_base + static_cast<size_t>(i) * steps
              : nullptr;
      traj.children.push_back(rebuild_vertex(
          child_pose.data() + static_cast<size_t>(i) * n_dims, child_g.data()[i],
          child_f.data()[i], child_time.data()[i], inter, controls, traj.path[p],
          env, steps, times, child_clock_base ? child_clock_base[i] : 0.f,
          child_clock_base != nullptr));
    }
    if (d.contains("goal_pose")) {
      auto goal_pose = field_f(d, "goal_pose");
      if (goal_pose.size() != n_dims) {
        throw std::invalid_argument("goal_pose must have length n_dims");
      }
      traj.goal.assign(goal_pose.data(), goal_pose.data() + n_dims);
    }
    if (d.contains("world")) {
      auto world = field_f(d, "world");
      traj.world.assign(world.data(), world.data() + world.size());
    }
    traj.steps = steps;
    library.trajs.push_back(std::move(traj));
  }
  index_library(library);
  return library;
}

void record_solution(
    Library &library,
    const std::vector<std::shared_ptr<Node>> &path,
    const igha::unordered_set<std::shared_ptr<Node>> &Seen,
    std::priority_queue<std::shared_ptr<Node>, std::vector<std::shared_ptr<Node>>,
                        NodePtrCompare>
        Q_v,
    const igha::unordered_set<std::shared_ptr<Node>> &inactive_Q_v,
    const float *goal_pose, Environment *env) {
  if (path.empty()) {
    return;
  }
  library.trajs.push_back(
      capture_trajectory(path, Seen, std::move(Q_v), inactive_Q_v));
  auto &traj = library.trajs.back();
  if (goal_pose != nullptr) {
    traj.goal.assign(goal_pose, goal_pose + n_dims);
  }
#ifdef IGHASTAR_STAMP_WORLD
  if (env != nullptr) {
    IGHASTAR_STAMP_WORLD(env, traj.world);
  }
#else
  (void)env;
#endif
  if (env != nullptr) {
    traj.steps = env->timesteps;
  }
  index_path(library, static_cast<int>(library.trajs.size()) - 1);
  library.used.push_back(0);
}

void select_trajectories(Library &library, Environment *env, const float *start,
                         const float *goal) {
  const int n = static_cast<int>(library.trajs.size());
  std::vector<std::vector<float>> goals(n);
  std::vector<std::vector<float>> worlds(n);
  for (int i = 0; i < n; ++i) {
    goals[i] = library.trajs[i].goal;
    worlds[i] = library.trajs[i].world;
  }
  std::vector<uint8_t> keep(n, 1);
  if (env != nullptr) {
    env->filter_trajectories(goals, worlds, start, goal, keep);
  }
  library.applicable = std::move(keep);
}

int reused_expand_index(bool saved_terminal, bool in_goal) {
  return (saved_terminal && !in_goal) ? -1 : 0;
}

int buffer_steps(int stored, int live) {
  return stored > 0 ? stored : live;
}

// A stored length of 0 is a legacy trajectory with no recorded length.
bool rollout_compatible(int stored, int live) {
  return stored <= 0 || stored == live;
}

bool library_reuse_self_check() {
  return reused_expand_index(true, false) == -1 &&
         reused_expand_index(true, true) == 0 &&
         reused_expand_index(false, false) == 0 && buffer_steps(1, 10) == 1 &&
         buffer_steps(0, 10) == 10 && rollout_compatible(0, 10) &&
         rollout_compatible(10, 10) && !rollout_compatible(1, 10);
}

py::list export_library(const Library &library, int timesteps) {
  py::list out;
  for (const auto &traj : library.trajs) {
    const int steps = buffer_steps(traj.steps, timesteps);
    out.append(export_trajectory(traj, steps));
  }
  return out;
}

bool library_links_ok(const Library &library) {
  if (library.trajs.empty()) {
    return false;
  }
  for (const auto &traj : library.trajs) {
    if (traj.path.empty()) {
      return false;
    }
    int roots = 0;
    for (const auto &node : traj.path) {
      if (!node->parent) {
        roots++;
        continue;
      }
      bool found = false;
      for (const auto &other : traj.path) {
        if (other == node->parent) {
          found = true;
        }
      }
      if (!found) {
        return false;
      }
    }
    if (roots != 1) {
      return false;
    }
    for (const auto &child : traj.children) {
      if (!child->parent) {
        return false;
      }
      bool parent_on_path = false;
      bool self_on_path = false;
      for (const auto &node : traj.path) {
        if (node == child->parent) {
          parent_on_path = true;
        }
        if (node == child) {
          self_on_path = true;
        }
      }
      if (!parent_on_path || self_on_path) {
        return false;
      }
    }
  }
  return true;
}

std::vector<std::shared_ptr<Node>>
attach_nearmeets(Library &library, const std::shared_ptr<Node> &u,
                 const std::shared_ptr<Node> &goal, Environment *env) {
  std::vector<std::shared_ptr<Node>> out;
  if (!library_reuse_self_check()) {
    throw std::logic_error("library reuse self-check failed");
  }
  if (!u || !goal || !env || library.trajs.empty()) {
    return out;
  }
  auto found = library.lcr.find(u->LCR_index);
  if (found == library.lcr.end()) {
    return out;
  }
  // Every LCR hit goes into one solve, then one edge build. Rank by the cost
  // that edge actually stores. A failed edge leaves the trajectory free for
  // another hit.
  struct Cand {
    int traj;
    int idx;
  };
  std::vector<Cand> cands;
  std::vector<std::pair<std::shared_ptr<Node>, std::shared_ptr<Node>>> pairs;
  for (const auto &hit : found->second) {
    const int traj = hit.first;
    const int idx = hit.second;
    if (traj < 0 || traj >= static_cast<int>(library.used.size()) ||
        library.used[traj]) {
      continue;
    }
    if (!library.applicable.empty() &&
        (traj >= static_cast<int>(library.applicable.size()) ||
         !library.applicable[traj])) {
      continue;
    }
    // Playback and the tree export read every edge at the live rollout length.
    // A different stored length would read past, or truncate, those buffers.
    if (!rollout_compatible(library.trajs[traj].steps, env->timesteps)) {
      continue;
    }
    const auto &path = library.trajs[traj].path;
    if (path.empty() || idx < 0 || idx >= static_cast<int>(path.size())) {
      continue;
    }
    cands.push_back({traj, idx});
    pairs.emplace_back(u, path[idx]);
  }
  if (cands.empty()) {
    return out;
  }
  std::vector<bool> valid;
  std::vector<std::vector<float>> connections;
  env->solve_2pBVP(pairs, valid, connections);
  struct Best {
    int idx;
    float spliced;
    MeetLink link;
  };
  igha::unordered_map<int, Best> best;
  for (size_t n = 0; n < cands.size(); ++n) {
    if (n >= valid.size() || !valid[n]) {
      continue;
    }
    const auto &path = library.trajs[cands[n].traj].path;
    const int idx = cands[n].idx;
    MeetLink link = connect_meet(env, u, path[idx], connections[n], 0);
    if (!link.edge.ok) {
      continue;
    }
    const float base =
        (link.from_parent && u->parent) ? u->parent->g : u->g;
    const float spliced =
        base + link.edge.cost + (path[0]->g - path[idx]->g);
    auto it = best.find(cands[n].traj);
    if (it != best.end() && !(spliced < it->second.spliced)) {
      continue;
    }
    best[cands[n].traj] = Best{idx, spliced, std::move(link)};
  }
  for (const auto &kv : best) {
    const int traj = kv.first;
    const int k = kv.second.idx;
    const auto &path = library.trajs[traj].path;
    // Both solvers prefix the library vertex with u->parent. mpc integrates a
    // new edge from there. geometric reuses the edge that already reached u.
    // A parentless u keeps the interpolated shortcut under u.
    const MeetLink &link = kv.second.link;
    const MeetEdge &edge = link.edge;
    library.used[traj] = 1;
    const int stored = buffer_steps(library.trajs[traj].steps, env->timesteps);
    const std::shared_ptr<Node> meet_parent =
        (link.from_parent && u->parent) ? u->parent : u;
    const float g_meet = meet_parent->g + edge.cost;
    const float g_old_meet = path[k]->g;
    const float offset = edge.arrival - path[k]->time;
    std::vector<std::shared_ptr<Node>> copies(static_cast<size_t>(k) + 1);
    for (int i = k; i >= 0; --i) {
      const float g_new = g_meet + (path[i]->g - g_old_meet);
      const float h = env->heuristic(path[i]->pose, goal->pose);
      const std::shared_ptr<Node> parent =
          (i == k) ? meet_parent : copies[static_cast<size_t>(i) + 1];
      std::vector<float> shifted;
      const float *times = nullptr;
      const float *poses = path[i]->intermediate_poses;
      const float *ctrls = path[i]->intermediate_controls;
      float arrival = path[i]->time + offset;
      if (i == k) {
        poses = edge.poses.empty() ? nullptr : edge.poses.data();
        ctrls = edge.controls.empty() ? nullptr : edge.controls.data();
        times = edge.times.empty() ? nullptr : edge.times.data();
        arrival = edge.arrival;
      } else if (path[i]->intermediate_times != nullptr && stored > 0) {
        shifted.resize(stored);
        for (int t = 0; t < stored; ++t) {
          shifted[static_cast<size_t>(t)] =
              path[i]->intermediate_times[t] + offset;
        }
        times = shifted.data();
      }
      // The meeting edge was just built at the live rollout length. Suffix
      // nodes keep the length they were stored with.
      const int node_steps = (i == k) ? env->timesteps : stored;
      auto copy = rebuild_vertex(path[i]->pose, g_new, g_new + h,
                                 path[i]->time_direction, poses, ctrls, parent,
                                 env, node_steps, times, arrival, true);
      // path[0] is the saved terminal. Leave it expandable when this query's
      // goal is somewhere else, so the search can continue through it.
      copy->expand_index = reused_expand_index(
          i == 0, env->reached_goal_region(copy, goal));
      copies[static_cast<size_t>(i)] = copy;
      out.push_back(copy);
    }
    for (const auto &child : library.trajs[traj].children) {
      int parent_on_suffix = -1;
      for (int i = 0; i <= k; ++i) {
        if (path[i] == child->parent) {
          parent_on_suffix = i;
          break;
        }
      }
      if (parent_on_suffix < 0) {
        continue;
      }
      const float g_new = copies[static_cast<size_t>(parent_on_suffix)]->g +
                          (child->g - path[parent_on_suffix]->g);
      const float h = env->heuristic(child->pose, goal->pose);
      std::vector<float> shifted;
      const float *times = nullptr;
      if (child->intermediate_times != nullptr && stored > 0) {
        shifted.resize(stored);
        for (int t = 0; t < stored; ++t) {
          shifted[static_cast<size_t>(t)] =
              child->intermediate_times[t] + offset;
        }
        times = shifted.data();
      }
      auto copy = rebuild_vertex(
          child->pose, g_new, g_new + h, child->time_direction,
          child->intermediate_poses, child->intermediate_controls,
          copies[static_cast<size_t>(parent_on_suffix)], env, stored, times,
          child->time + offset, true);
      copy->expand_index = -1;
      out.push_back(copy);
    }
  }
  return out;
}

// ---- Tree warmstart (search(..., warmstart=path)) ----
// A saved tree (np.savez of get_search_tree()'s fields: poses, parents, g, and optionally status, has_edge, edges,
// edge_controls, time_direction, time, intermediate_times, has_times), read into plain arrays. edge_controls may also
// be one control per vertex, held for the whole edge (the Push-T farms' files).
struct WarmTree {
  int64_t n = 0;
  int steps = 0;  // ticks per edge in edges / controls / times (env->timesteps), 0 when the file has none
  std::vector<float> poses, g, edges, controls, times, clock;
  std::vector<int64_t> parents;
  std::vector<int8_t> status;  // SearchTree::Status; empty: every vertex is treated as unexpanded
  std::vector<int32_t> expand_index;  // >= 0: expanded (a Solution vertex was goal-tested, maybe not expanded)
  std::vector<uint8_t> has_edge, has_times, has_controls, cleared;
  std::vector<int32_t> time_direction;
};

WarmTree read_warmstart_tree(const std::string &path, int timesteps) {
  py::gil_scoped_acquire gil;  // the search may run with the GIL released
  py::object z = py::module_::import("numpy").attr("load")(path);
  auto has = [&](const char *k) { return z.attr("__contains__")(k).cast<bool>(); };
  auto arr = [&](const char *k) { return z.attr("__getitem__")(k); };
  WarmTree t;
  auto poses = arr("poses").cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
  if (poses.ndim() != 2 || poses.shape(1) != n_dims)
    throw std::invalid_argument("warmstart tree: poses must have shape [N, n_dims]");
  t.n = poses.shape(0);
  t.poses.assign(poses.data(), poses.data() + poses.size());
  auto g = arr("g").cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
  auto parents = arr("parents").cast<py::array_t<int64_t, py::array::c_style | py::array::forcecast>>();
  if (g.size() != t.n || parents.size() != t.n)
    throw std::invalid_argument("warmstart tree: g and parents must have one entry per vertex");
  t.g.assign(g.data(), g.data() + t.n);
  t.parents.assign(parents.data(), parents.data() + t.n);
  auto bytes = [&](const char *k, auto &out) {
    using T = typename std::decay_t<decltype(out)>::value_type;
    if (!has(k)) return;
    auto a = arr(k).cast<py::array_t<T, py::array::c_style | py::array::forcecast>>();
    if (a.size() != t.n) throw std::invalid_argument(std::string("warmstart tree: ") + k + " must have N entries");
    out.assign(a.data(), a.data() + t.n);
  };
  bytes("status", t.status);
  bytes("expand_index", t.expand_index);
  bytes("has_edge", t.has_edge);
  bytes("has_controls", t.has_controls);
  if (has("cleared")) {
    auto c = arr("cleared").cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();
    if (c.ndim() != 2 || c.shape(0) != t.n || c.shape(1) != kNodeFlags)
      throw std::invalid_argument("warmstart tree: cleared must have shape [N, " + std::to_string(kNodeFlags) +
                                  "] (one flag per T of this environment)");
    t.cleared.assign(c.data(), c.data() + c.size());
  }
  bytes("time_direction", t.time_direction);
  bytes("time", t.clock);
  // An exporter with no edge states (e.g. PUSHT_SKIP_EDGES) writes zero-length buffers: treat them as absent.
  auto present = [&](const char *k) { return has(k) && arr(k).attr("size").cast<int64_t>() > 0; };
  if (present("edges") || present("edge_controls")) {
    t.steps = timesteps;
#ifdef IGHASTAR_LIBRARY_TIMESTEPS_FROM_EXPORT  // generic: env->timesteps is the config's hint until a rollout runs
    for (const char *k : {"edges", "edge_controls"}) {
      if (!present(k))
        continue;
      py::array a = arr(k);
      if (a.ndim() == 3) {
        t.steps = static_cast<int>(a.shape(1));
        break;
      }
    }
#endif
    if (present("edges")) {
      auto e = arr("edges").cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
      if (e.ndim() != 3 || e.shape(0) != t.n || e.shape(1) != t.steps || e.shape(2) != n_dims)
        throw std::invalid_argument("warmstart tree: edges must have shape [N, timesteps, n_dims]");
      t.edges.assign(e.data(), e.data() + e.size());
    }
    if (present("edge_controls")) {
      auto c = arr("edge_controls").cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
      if (c.ndim() == 3 && c.shape(0) == t.n && c.shape(1) == t.steps && c.shape(2) == n_cont) {
        t.controls.assign(c.data(), c.data() + c.size());
      } else if (c.ndim() == 2 && c.shape(0) == t.n && c.shape(1) == n_cont) {  // held for the edge
        t.controls.resize(static_cast<size_t>(t.n) * t.steps * n_cont);
        for (int64_t i = 0; i < t.n; ++i)
          for (int k = 0; k < t.steps; ++k)
            std::copy(c.data() + i * n_cont, c.data() + (i + 1) * n_cont,
                      t.controls.begin() + (i * t.steps + k) * n_cont);
      } else {
        throw std::invalid_argument("warmstart tree: edge_controls must be [N, timesteps, n_cont] or [N, n_cont]");
      }
    }
    if (present("intermediate_times") && has("has_times")) {
      auto it = arr("intermediate_times").cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
      if (it.ndim() != 2 || it.shape(0) != t.n || it.shape(1) != t.steps)
        throw std::invalid_argument("warmstart tree: intermediate_times must have shape [N, timesteps]");
      t.times.assign(it.data(), it.data() + it.size());
      bytes("has_times", t.has_times);
    }
  }
  z.attr("close")();
  return t;
}

// Rebuild a saved tree under this search's start and goal. The saved root must be the start (its pose within 1e-4);
// it becomes start_node. With extra_roots (a backward tree, whose goal samples are roots too), the other roots are
// rebuilt as roots; without, a second root is refused. Every other vertex is rebuilt with f = g + h toward this goal (f_ada = f, as for library
// vertices). Expanded vertices go to `seen` unless they are in the goal region, so the search goal-tests them; the
// rest (open, inactive, pruned) go to `frontier`. Of several vertices with one hash, one enters the queues: one in the
// goal region if any, else the cheapest (the start keeps its own hash). Returns whether the start itself goes to `seen`.
// shortcut: an expanded vertex stays closed toward a new goal, but an environment's successors can depend on the goal
// (pusht_multi's select_tee builds the actions around the first T not at its goal), so a closed vertex can lack
// successors the new search would generate. Exact toward the tree's own goal; reopen vertices whose successor set
// would change (an environment hook at load) if warm starts toward new goals need completeness.
bool load_warmstart_tree(const WarmTree &t, Environment *env, const std::shared_ptr<Node> &start_node,
                         const std::shared_ptr<Node> &goal_node, std::vector<std::shared_ptr<Node>> &seen,
                         std::vector<std::shared_ptr<Node>> &frontier, bool extra_roots = false) {
  auto is_start = [&](int64_t i) {
    for (int d = 0; d < n_dims; ++d) {
      const float a = t.poses[i * n_dims + d], b = start_node->pose[d];
      if (!(std::fabs(a - b) <= 1e-4f * std::max(1.f, std::fabs(b))))
        return false;
    }
    return true;
  };
  int64_t root = -1;
  std::vector<int64_t> others;  // roots that are not the start (extra_roots)
  std::vector<std::vector<int64_t>> children(t.n);
  for (int64_t i = 0; i < t.n; ++i) {
    if (t.parents[i] < 0) {
      if (extra_roots && !(root < 0 && is_start(i))) {
        others.push_back(i);
        continue;
      }
      if (root >= 0) throw std::invalid_argument("warmstart tree has more than one root");
      root = i;
    } else if (t.parents[i] >= t.n) {
      throw std::invalid_argument("warmstart tree: a parent index is outside the tree");
    } else {
      children[t.parents[i]].push_back(i);
    }
  }
  if (root < 0) throw std::invalid_argument("warmstart tree: no root is this search's start");
  if (!is_start(root)) {
    std::string diff;
    for (int d = 0; d < n_dims; ++d)
      diff += " " + std::to_string(t.poses[root * n_dims + d]) + "/" + std::to_string(start_node->pose[d]);
    throw std::invalid_argument("warmstart tree: its root is not this search's start (root/start:" + diff + ")");
  }
  auto expanded = [&](int64_t i) {  // Solution alone means goal-tested: the search stops before Succ there
    if (!t.expand_index.empty())
      return t.expand_index[i] >= 0;
    return !t.status.empty() && t.status[i] == SearchTree::Expanded;
  };
  igha::unordered_map<size_t, int64_t> rep;  // hash -> the vertex that stands for it in the queues (below)
  std::vector<char> at_goal(t.n, 0);
  std::vector<std::shared_ptr<Node>> node(t.n);
  node[root] = start_node;
  std::vector<int64_t> order{root};
  order.insert(order.end(), others.begin(), others.end());
  for (size_t k = 0; k < order.size(); ++k)  // parents before children (the saved order need not be)
    for (int64_t c : children[order[k]]) order.push_back(c);
  std::vector<float> flip_inter(static_cast<size_t>(t.steps) * n_dims), flip_times(t.steps);
  for (size_t k = 1; k < order.size(); ++k) {
    const int64_t i = order[k];
    const int td = t.time_direction.empty() ? 1 : t.time_direction[i];
    const bool edge = t.parents[i] >= 0 && (t.has_edge.empty() || t.has_edge[i]);
    const size_t row = static_cast<size_t>(i) * t.steps;
    const float *inter = edge && !t.edges.empty() ? t.edges.data() + row * n_dims : nullptr;
    const bool held = t.has_controls.empty() ? edge : t.parents[i] >= 0 && t.has_controls[i];
    const float *ctrl = held && !t.controls.empty() ? t.controls.data() + row * n_cont : nullptr;
    const float *times = !t.times.empty() && t.has_times[i] ? t.times.data() + row : nullptr;
    if (td < 0) {  // the export writes a backward edge parent to vertex; the node keeps it reversed (export_search_tree)
      for (int s = 0; s < t.steps; ++s) {
        if (inter)
          std::copy(inter + (t.steps - 1 - s) * n_dims, inter + (t.steps - s) * n_dims,
                    flip_inter.begin() + s * n_dims);
        if (times)
          flip_times[s] = times[t.steps - 1 - s];
      }
      inter = inter ? flip_inter.data() : nullptr;
      times = times ? flip_times.data() : nullptr;
    }
    auto v = rebuild_vertex(t.poses.data() + i * n_dims, t.g[i], 0.f, td, inter, ctrl,
                            t.parents[i] >= 0 ? node[t.parents[i]] : nullptr, env, t.steps, times,
                            t.clock.empty() ? 0.f : t.clock[i], !t.clock.empty());
    if (!t.cleared.empty())  // saved node flags: a T cleared mid-edge, which an edge-less file cannot replay; before f
      add_flags(*v, t.cleared.data() + static_cast<size_t>(i) * kNodeFlags);
#ifdef IGHASTAR_WARMSTART_H  // an environment whose h depends on node flags the loader restored (pusht_multi clearing)
    v->f = v->g + IGHASTAR_WARMSTART_H(env, *v, *goal_node);
#else
    v->f = v->g + env->heuristic(v->pose, goal_node->pose);
#endif
    v->f_ada = v->f;
    v->discover_index = 0;
    v->expand_index = expanded(i) ? 0 : -1;  // 0: expanded before this search (the library's reused vertices too)
    v->loaded_without_edges = t.parents[i] >= 0 && inter == nullptr;
    node[i] = v;
    at_goal[i] = env->reached_goal_region(v, goal_node);
    auto [it, fresh] = rep.try_emplace(v->hash, i);
    if (!fresh && (at_goal[i] > at_goal[it->second] ||
                   (at_goal[i] == at_goal[it->second] && t.g[i] < t.g[it->second])))
      it->second = i;
  }
  // Every vertex is built (parents, edges and expansion state kept), but one vertex per hash enters the queues, as
  // in a search: a vertex in the goal region first, so a saved solution is goal-tested, then the cheapest. A file
  // can hold several vertices with one hash: process_successors keeps reused library vertices whatever their hash.
  for (size_t k = 1; k < order.size(); ++k) {
    const int64_t i = order[k];
    const auto &v = node[i];
    if (v->hash == start_node->hash || rep.at(v->hash) != i)
      continue;
    (expanded(i) && !at_goal[i] ? seen : frontier).push_back(v);
  }
  const bool start_seen = expanded(root) && !env->reached_goal_region(start_node, goal_node);
  if (start_seen)
    start_node->expand_index = 0;
  return start_seen;
}

void bind_search_tree(py::module_ &m) {
  auto to_tensor = [](const auto &values, std::vector<int64_t> shape,
                      torch::ScalarType dtype) {
    using T = typename std::decay_t<decltype(values)>::value_type;
    return torch::from_blob(const_cast<T *>(values.data()), shape,
                            torch::TensorOptions().dtype(dtype))
        .clone();
  };
  py::class_<SearchTree, std::shared_ptr<SearchTree>>(m, "SearchTree",
                                                      py::module_local())
      .def_readonly("num_nodes", &SearchTree::num_nodes)
      .def_readonly("state_dim", &SearchTree::state_dim)
      .def_readonly("control_dim", &SearchTree::control_dim)
      .def_readonly("timesteps", &SearchTree::timesteps)
      .def_readonly("best_cost", &SearchTree::best_cost)
      .def_readonly("best_index", &SearchTree::best_index)
      .def_readonly("expansions", &SearchTree::expansions)
      .def_readonly("budget_exhausted", &SearchTree::budget_exhausted)
      .def_property_readonly("poses", [to_tensor](const SearchTree &t) {
        return to_tensor(t.poses, {t.num_nodes, t.state_dim}, torch::kFloat32);
      })
      .def_property_readonly("parents", [to_tensor](const SearchTree &t) {
        return to_tensor(t.parents, {t.num_nodes}, torch::kInt64);
      })
      .def_property_readonly("g", [to_tensor](const SearchTree &t) {
        return to_tensor(t.g, {t.num_nodes}, torch::kFloat32);
      })
      .def_property_readonly("f", [to_tensor](const SearchTree &t) {
        return to_tensor(t.f, {t.num_nodes}, torch::kFloat32);
      })
      .def_property_readonly("f_ada", [to_tensor](const SearchTree &t) { // Adaptive IGHA*'s g + h_ada
        return to_tensor(t.f_ada, {t.num_nodes}, torch::kFloat32);
      })
      .def_property_readonly("time", [to_tensor](const SearchTree &t) {
        return to_tensor(t.time, {t.num_nodes}, torch::kFloat32);
      })
      .def_property_readonly("hash", [to_tensor](const SearchTree &t) {
        return to_tensor(t.hash, {t.num_nodes}, torch::kInt64);
      })
      .def_property_readonly("levels", [to_tensor](const SearchTree &t) {
        return to_tensor(t.levels, {t.num_nodes}, torch::kInt32);
      })
      .def_property_readonly("has_controls", [to_tensor](const SearchTree &t) {
        return to_tensor(t.has_controls, {t.num_nodes}, torch::kUInt8);
      })
      .def_property_readonly("cleared", [to_tensor](const SearchTree &t) {
        return to_tensor(t.cleared, {t.num_nodes, t.n_flags}, torch::kUInt8);
      })
      .def_property_readonly("status", [to_tensor](const SearchTree &t) {
        return to_tensor(t.status, {t.num_nodes}, torch::kInt8);
      })
      .def_property_readonly("time_direction", [to_tensor](const SearchTree &t) {
        return to_tensor(t.time_direction, {t.num_nodes}, torch::kInt32);
      })
      .def_property_readonly("discover_index", [to_tensor](const SearchTree &t) {
        return to_tensor(t.discover_index, {t.num_nodes}, torch::kInt32);
      })
      .def_property_readonly("expand_index", [to_tensor](const SearchTree &t) {
        return to_tensor(t.expand_index, {t.num_nodes}, torch::kInt32);
      })
      .def_property_readonly("has_edge", [to_tensor](const SearchTree &t) {
        return to_tensor(t.has_edge, {t.num_nodes}, torch::kUInt8).to(torch::kBool);
      })
      .def_property_readonly("edges", [to_tensor](const SearchTree &t) {
        return to_tensor(t.edges, {t.num_nodes, t.timesteps, t.state_dim},
                         torch::kFloat32);
      })
      .def_property_readonly("edge_controls", [to_tensor](const SearchTree &t) {
        return to_tensor(t.edge_controls,
                         {t.num_nodes, t.timesteps, t.control_dim},
                         torch::kFloat32);
      })
      .def_property_readonly("intermediate_times", [to_tensor](const SearchTree &t) {
        return to_tensor(t.intermediate_times, {t.num_nodes, t.timesteps},
                         torch::kFloat32);
      })
      .def_property_readonly("has_times", [to_tensor](const SearchTree &t) {
        return to_tensor(t.has_times, {t.num_nodes}, torch::kUInt8).to(torch::kBool);
      })
      .def("path_to", &SearchTree::path_to, py::arg("index"),
           "Node indices from the root to `index`.")
      .def_property_readonly_static("STATUS", [](py::object) {
        py::dict names;
        names["expanded"] = int(SearchTree::Expanded);
        names["solution"] = int(SearchTree::Solution);
        names["open"] = int(SearchTree::Open);
        names["inactive"] = int(SearchTree::Inactive);
        names["pruned"] = int(SearchTree::Pruned);
        return names;
      });
}

} // namespace tree_utils
