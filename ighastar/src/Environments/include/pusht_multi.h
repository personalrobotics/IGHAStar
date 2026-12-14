// Two-tee Push-T for IGHAStar. Chipmunk only. Open right wall, one static square.
// State [16]: ax ay t0x t0y t0a t1x t1y t1a avx avy t0vx t0vy t0w t1vx t1vy t1w
// Clear bits live on Node, not in the state and not in the hash.
#pragma once
#include "pusht_goal.h"

#include <algorithm>
#include <limits>
#include "solve_2pbvp.h"
#include <boost/functional/hash.hpp>
#include <cmath>
#include <cstring>
#include <string>
#include <pybind11/stl.h>
#include <torch/extension.h>
#include <vector>

#include <pusht_multi_physics.h>
#include <pusht_qs.h>
#include "lazy_index.h"

using namespace std;

constexpr int n_dims = pusht_multi_physics::kStateDim;
constexpr int kNumAgents = pusht_multi_physics::kNumAgents;
constexpr int kNumTees = pusht_multi_physics::kNumTees;
// Poses only: every agent xy, then both tee poses. Velocities are not hashed.
constexpr int hash_dims = 2 * kNumAgents + 3 * kNumTees;
constexpr int n_cont = 2 * kNumAgents;

inline size_t calc_hash(float *pose, const float *resolution) {
  std::size_t hash_val = 0;
  for (int i = 0; i < hash_dims; ++i) {
    boost::hash_combine(hash_val, std::hash<size_t>{}(static_cast<int64_t>(
                                      std::round(pose[i] / resolution[i]))));
  }
  return hash_val;
}

#define NODE_NFLAGS kNumTees
#include "node.h"
#include "progress_counters.h"
#include "trajectory_export.h"

// A stored trajectory matches this query when its goal is within tolerance
// and, if a map was saved with it, that map is the one loaded now. An empty
// stored goal is a library from before stamps existed, and it is kept.
// Start is not part of the match: another start of the same slot still applies.
inline bool traj_matches_problem(const float *goal, const float *tolerance,
                                const std::vector<int> &angular,
                                const std::vector<float> &stored_goal,
                                const std::vector<float> &stored_world,
                                const std::vector<float> &world) {
  if (goal == nullptr ||
      static_cast<int>(stored_goal.size()) != n_dims) {
    return true;
  }
  NearMeet2PBVP probe;
  probe.n_dims = n_dims;
  probe.angular_dims = angular;
  if (!probe.within_tolerance(stored_goal.data(), goal, tolerance)) {
    return false;
  }
  if (stored_world.empty()) {
    return true;
  }
  if (stored_world.size() != world.size()) {
    return false;
  }
  for (size_t i = 0; i < world.size(); ++i) {
    if (stored_world[i] != world[i]) {
      return false;
    }
  }
  return true;
}

// Passing every collected trajectory must still return each one that was
// generated for this goal and this map, and must drop a different goal or wall.
inline bool traj_filter_self_check() {
  std::vector<float> goal_a(n_dims, 0.f);
  std::vector<float> goal_b = goal_a;
  goal_b[0] = 10.f;
  std::vector<float> world_a = {1.f, 0.f, 0.f, 1.f, 0.f};
  std::vector<float> world_b = {1.f, 2.f, 0.f, 1.f, 0.f};
  std::vector<float> tol(n_dims, 1e-3f);
  const std::vector<int> angular = {4};
  std::vector<float> goal_wrap = goal_a;
  goal_wrap[4] = 6.f;
  const std::vector<std::vector<float>> goals = {goal_a, goal_a, goal_b,
                                                  goal_a, goal_wrap};
  const std::vector<std::vector<float>> worlds = {world_a, world_a, world_b,
                                                   world_b, world_a};
  std::vector<uint8_t> keep(goals.size(), 0);
  for (size_t i = 0; i < goals.size(); ++i) {
    keep[i] = traj_matches_problem(goal_a.data(), tol.data(), angular, goals[i],
                                   worlds[i], world_a)
                  ? 1
                  : 0;
  }
  std::vector<float> loose = tol;
  loose[4] = 0.3f;
  const bool wrapped = traj_matches_problem(goal_a.data(), loose.data(), angular,
                                             goal_wrap, world_a, world_a);
  return keep[0] && keep[1] && !keep[2] && !keep[3] && !keep[4] && wrapped;
}

class Environment {
public:
  // search(..., progress=fn) reports this under "env" (Environments/README.md).
  ProgressCounters progress_counters;
  std::map<std::string, long long> progress() const {
    return progress_counters.report();
  }

private:
  int n_succ;
  int n_substeps;
  int n_directions;
  float epsilon[n_dims];
  float workspace_lo, workspace_hi, agent_x_hi;
  float exit_x0, exit_x1, exit_y0, exit_y1;
  float max_agent_force = INFINITY;  // node_info max_agent_force: the cap of the joint that drives each pusher
  // Active interior walls for the search. A batch validity call also keeps
  // the raw rows so each state can use its own maze.
  pusht_multi_physics::WallSpec walls_[pusht_multi_physics::kMaxWalls];
  int n_walls_ = 0;
  std::vector<float> world_rows;
  int world_stride = 0;
  bool world_is_batch = false;
  std::vector<float> action_radii;
  float edge_cost;
  float max_agent_vel;
  float max_penetration_px;
  // Contact overlap (px) the start and goal check allows. See start_overlap_px
  // in the constructor.
  float start_overlap_px;
  bool rearrange;     // pose goal per tee. Clear uses the exit box.
  // Rearrange heuristics (node_info). h_admissible: the search's h is h_bound, an admissible and consistent bound
  // for any number of pushers and Ts; off, h_rearrange as before. h_tee_vel: the T speed h_bound assumes. The
  // adaptive heuristic for Adaptive IGHA* (f_ada) is mj_pusht's (#26): h_ada_weight * h_rearrange_sum +
  // h_ada_approach_weight * approach_time. h_mode adaptive_form: the search's h is that same form (mj_pusht's
  // search heuristic, #70), for every layout; h_admissible takes priority.
  bool h_admissible = false;
  bool h_adaptive_form = false;
  bool want_f_ada = false; // the config runs Adaptive IGHA* (an adaptive section): only then is f_ada computed
  float h_tee_vel = 0.f;
  float h_ada_weight = 4.f, h_ada_approach_weight = 1.f;
  bool close_right;   // fourth wall. Rearrange closes it. Clear leaves it open.
  // Two-agent constraints. Agent 0 keeps y >= agent_y_split (top half, y is up)
  // and agent 1 keeps y <= agent_y_split. Centers stay min_agent_sep apart.
  // Both are off unless the config sets them.
  bool split_agents = false;
  float agent_y_split = 256.f;
  float min_agent_sep = 0.f;


public:
  int timesteps;
  int time_direction;
  float resolution[n_dims];
  float tolerance[n_dims];
  float local_controllability_radius[n_dims];
  // Meet acceptance. The first hash_dims entries are the config. The rest are
  // velocities, which the meet does not check.
  float mpc_solve_tolerance[n_dims];
  NearMeet2PBVP near_meet_;
#define IGHASTAR_MEET_ANGULAR_DIMS(env) ((env)->near_meet_.angular_dims)
  sampling::GoalSamplingConfig goal_sampling;
  float division_factor;

  Environment(const py::dict &config, int time_direction_ = 1)
      : max_agent_force(1.0e9f), rearrange(false), close_right(false),
        time_direction(time_direction_) {
    auto info = config["experiment_info_default"].cast<py::dict>();
    auto node_info = info["node_info"].cast<py::dict>();

    division_factor = info["division_factor"].cast<float>();
    const bool adaptive_config = config.contains("adaptive") || info.contains("adaptive");
    n_substeps = node_info.contains("n_substeps")
                     ? node_info["n_substeps"].cast<int>()
                     : pusht_multi_physics::kDefaultSubsteps;
    timesteps = n_substeps;
    workspace_lo = node_info.contains("workspace_lo")
                       ? node_info["workspace_lo"].cast<float>()
                       : 0.f;
    workspace_hi = node_info.contains("workspace_hi")
                       ? node_info["workspace_hi"].cast<float>()
                       : 512.f;
    agent_x_hi =
        node_info.contains("agent_x_hi") ? node_info["agent_x_hi"].cast<float>()
                                        : 700.f;
    exit_x0 = node_info.contains("exit_x0") ? node_info["exit_x0"].cast<float>()
                                           : 512.f;
    exit_x1 = node_info.contains("exit_x1") ? node_info["exit_x1"].cast<float>()
                                           : 700.f;
    exit_y0 = node_info.contains("exit_y0") ? node_info["exit_y0"].cast<float>()
                                           : 0.f;
    exit_y1 = node_info.contains("exit_y1") ? node_info["exit_y1"].cast<float>()
                                           : 512.f;
    if (node_info.contains("agent_y_split")) {
      split_agents = true;
      agent_y_split = node_info["agent_y_split"].cast<float>();
    }
    if (node_info.contains("min_agent_separation"))
      min_agent_sep = node_info["min_agent_separation"].cast<float>();
    if (node_info.contains("max_agent_force"))
      max_agent_force = node_info["max_agent_force"].cast<float>();
    if (node_info.contains("objective")) {
      rearrange = node_info["objective"].cast<std::string>() == "rearrange";
    }
    want_f_ada = rearrange && adaptive_config;
    // Clear leaves the right wall open. Rearrange closes the box.
    close_right = rearrange;
    if (node_info.contains("open_right")) {
      close_right = !node_info["open_right"].cast<bool>();
    }
    edge_cost = static_cast<float>(n_substeps) *
                static_cast<float>(pusht_multi_physics::kDt);
    if (!node_info.contains("num_tees") ||
        node_info["num_tees"].cast<int>() != kNumTees) {
      throw std::runtime_error(
          "pusht_multi num_tees does not match this build");
    }
    set_resolutions(info);
    set_controls(node_info);
    goal_sampling = sampling::load_goal_sampling(
        config, n_dims, local_controllability_radius);
    std::vector<int> tee_angles;
    tee_angles.reserve(kNumTees);
    for (int i = 0; i < kNumTees; i++) {
      tee_angles.push_back(pusht_multi_physics::tee_pose(i) + 2);
    }
    near_meet_.load(config, n_dims, local_controllability_radius, tee_angles,
                    n_cont);
    if (!traj_filter_self_check()) {
      throw std::runtime_error("trajectory filter self-check failed");
    }
  }

  virtual ~Environment() {
  }

  static std::vector<float> as_fvec(const py::handle &h) {
    std::vector<float> out;
    for (auto item : h.cast<py::sequence>()) {
      out.push_back(py::float_(item).cast<float>());
    }
    return out;
  }

  void set_resolutions(py::dict &info) {
    auto res = as_fvec(info["resolution"]);
    auto tol = as_fvec(info["tolerance"]);
    std::vector<float> eps = as_fvec(info["epsilon"]);
    if ((int)res.size() != n_dims || (int)tol.size() != n_dims ||
        (int)eps.size() != n_dims) {
      throw std::runtime_error(
          "pusht_multi resolution, tolerance, and epsilon must each have length n_dims");
    }
    for (int i = 0; i < n_dims; i++) {
      resolution[i] = res[i];
      tolerance[i] = tol[i];
      epsilon[i] = eps[i];
    }
    if (info.contains("LCR")) {
      auto lcr = as_fvec(info["LCR"]);
      for (int i = 0; i < n_dims; i++) {
        local_controllability_radius[i] =
            (i < (int)lcr.size()) ? lcr[i] : epsilon[i];
      }
    } else {
      for (int i = 0; i < n_dims; i++) {
        local_controllability_radius[i] = epsilon[i];
      }
    }
    for (int i = 0; i < n_dims; i++) {
      mpc_solve_tolerance[i] = tolerance[i];
    }
    if (info.contains("mpc_solve_tolerance")) {
      auto meet = as_fvec(info["mpc_solve_tolerance"]);
      if ((int)meet.size() != hash_dims) {
        throw std::runtime_error(
            "pusht_multi mpc_solve_tolerance must have one entry per hashed dimension");
      }
      for (int i = 0; i < hash_dims; i++) {
        mpc_solve_tolerance[i] = meet[i];
      }
      for (int i = hash_dims; i < n_dims; i++) {
        mpc_solve_tolerance[i] = std::numeric_limits<float>::infinity();
      }
    }
  }

  void set_controls(py::dict &node_info) {
    n_directions = node_info.contains("n_directions")
                       ? node_info["n_directions"].cast<int>()
                       : 8;
    action_radii = node_info.contains("action_radii")
                       ? as_fvec(node_info["action_radii"])
                       : std::vector<float>{200.f};
    max_agent_vel = node_info.contains("max_agent_vel")
                        ? node_info["max_agent_vel"].cast<float>()
                        : 500.f;
    max_penetration_px = node_info.contains("max_penetration_px")
                             ? node_info["max_penetration_px"].cast<float>()
                             : 1.f;
    // A state reached in contact overlaps by Chipmunk's contact slop and more
    // while pushing. Over 450,401 nodes of a 20,000-expansion two-T search at
    // max_penetration_px 1, the deepest pusher-T overlap was 1.82 px and the
    // deepest T-T 1.62 px. Deeper overlap at the start or goal is refused.
    // 0 refuses any overlap.
    start_overlap_px = node_info.contains("start_overlap_px")
                           ? node_info["start_overlap_px"].cast<float>()
                           : 2.f;
    if (!(start_overlap_px >= 0.f))
      throw std::invalid_argument("pusht_multi start_overlap_px must be non-negative");
    // One agent moves per successor. The others are commanded to hold.
    n_succ = kNumAgents * (n_directions * int(action_radii.size()) + 1);
    // On 1,000 phys10k trees (918M edges), a T moved up to 92 px in one 0.33 s edge (279 px/s), faster than the
    // pusher. At 2 * max_agent_vel h_bound overestimated no best-path vertex and had no inconsistent edge
    // (Control_based_planning_benchmarks, scripts/utils/admissibility_check.py). At max_agent_vel it overestimated on 5 of the 1,000 trees.
    h_admissible = node_info.contains("h_admissible") && node_info["h_admissible"].cast<bool>();
    h_tee_vel = node_info.contains("h_tee_vel") ? node_info["h_tee_vel"].cast<float>() : 2.f * max_agent_vel;
    if (node_info.contains("h_mode")) {
      const auto mode = node_info["h_mode"].cast<std::string>();
      if (mode != "default" && mode != "adaptive_form")
        throw std::invalid_argument("pusht_multi h_mode must be default or adaptive_form, got " + mode);
      h_adaptive_form = mode == "adaptive_form";
    }
    if (node_info.contains("h_ada_weight"))
      h_ada_weight = node_info["h_ada_weight"].cast<float>();
    if (node_info.contains("h_ada_approach_weight"))
      h_ada_approach_weight = node_info["h_ada_approach_weight"].cast<float>();
    if (!(h_tee_vel > 0.f) || !std::isfinite(h_tee_vel))
      throw std::invalid_argument("pusht_multi h_tee_vel must be a positive finite number");
    if (!(h_ada_weight > 0.f) || !std::isfinite(h_ada_weight) || !(h_ada_approach_weight >= 0.f) ||
        !std::isfinite(h_ada_approach_weight))
      throw std::invalid_argument("pusht_multi h_ada_weight must be > 0 and h_ada_approach_weight >= 0, both finite");
  }

  // Row is [n, then n segments of x1, y1, x2, y2]. n above kMaxWalls throws.
  // A row of length 17 is the old gap encoding: orient, coord, gap_lo, gap_hi.
  // Each of those becomes the two solid pieces of a wall across the box.
  static int read_walls(const float *row, int stride,
                        pusht_multi_physics::WallSpec *out) {
    if (!row || stride < 5)
      return 0;
    int n = static_cast<int>(row[0]);
    if (n < 0)
      n = 0;
    if (stride == 1 + 4 * 4) {
      if (n > 4)
        n = 4;
      int w = 0;
      for (int i = 0; i < n; i++) {
        const float *p = row + 1 + 4 * i;
        float g0 = p[2];
        float g1 = p[3];
        if (g0 > g1)
          std::swap(g0, g1);
        const float a = pusht_multi_physics::kBoxLo;
        const float b = pusht_multi_physics::kBoxHi;
        if (p[0] < 0.5f) {
          if (w < pusht_multi_physics::kMaxWalls)
            out[w++] = {a, p[1], g0, p[1]};
          if (w < pusht_multi_physics::kMaxWalls)
            out[w++] = {g1, p[1], b, p[1]};
        } else {
          if (w < pusht_multi_physics::kMaxWalls)
            out[w++] = {p[1], a, p[1], g0};
          if (w < pusht_multi_physics::kMaxWalls)
            out[w++] = {p[1], g1, p[1], b};
        }
      }
      return w;
    }
    const int avail = (stride - 1) / 4;
    if (n > avail)
      n = avail;
    if (n > pusht_multi_physics::kMaxWalls)
      throw std::runtime_error("pusht_multi: " + std::to_string(n) + " wall segments, at most " +
                               std::to_string(pusht_multi_physics::kMaxWalls) + " are supported");
    for (int i = 0; i < n; i++) {
      const float *p = row + 1 + 4 * i;
      out[i] = {p[0], p[1], p[2], p[3]};
    }
    return n;
  }

  // One maze [n, wall...], or one maze per state [B, stride].
  void set_world(torch::Tensor world) {
    world_rows.clear();
    n_walls_ = 0;
    world_stride = 0;
    world_is_batch = false;
    if (!world.defined() || world.numel() < 1)
      return;
    auto w = world.to(torch::kCPU).to(torch::kFloat32).contiguous();
    world_rows.assign(w.data_ptr<float>(), w.data_ptr<float>() + w.numel());
    if (w.dim() == 2) {
      world_is_batch = true;
      world_stride = static_cast<int>(w.size(1));
    } else {
      world_stride = static_cast<int>(w.numel());
    }
    n_walls_ = read_walls(world_rows.data(), world_stride, walls_);
  }

  void tee_cog(const float *pose, int tee, float &cx, float &cy) const {
    const int b = pusht_multi_physics::tee_pose(tee);
    pusht_qs::Vec2 cog_l;
    pusht_qs::tee_cog_local(cog_l);
    const float c = std::cos(pose[b + 2]);
    const float s = std::sin(pose[b + 2]);
    pusht_qs::Vec2 w = pusht_qs::rot(cog_l, c, s);
    cx = pose[b] + w.x;
    cy = pose[b + 1] + w.y;
  }

  bool point_in_exit(float x, float y) const {
    return x >= exit_x0 && x <= exit_x1 && y >= exit_y0 && y <= exit_y1;
  }

  bool cog_in_exit(const float *pose, int tee) const {
    float cx, cy;
    tee_cog(pose, tee, cx, cy);
    return point_in_exit(cx, cy);
  }

  // Both rects of the tee. The exit box is convex, so a CoG outside it means
  // some corner is outside and the corner loop can be skipped.
  bool tee_in_exit(const float *pose, int tee) const {
    if (!cog_in_exit(pose, tee))
      return false;
    const int b = pusht_multi_physics::tee_pose(tee);
    const float c = std::cos(pose[b + 2]);
    const float s = std::sin(pose[b + 2]);
    pusht_qs::LocalRect rects[2];
    pusht_qs::tee_rects(rects[0], rects[1]);
    for (const auto &r : rects) {
      const float xs[2] = {r.xmin, r.xmax};
      const float ys[2] = {r.ymin, r.ymax};
      for (float lx : xs) {
        for (float ly : ys) {
          const pusht_qs::Vec2 w = pusht_qs::rot({lx, ly}, c, s);
          if (!point_in_exit(pose[b] + w.x, pose[b + 1] + w.y))
            return false;
        }
      }
    }
    return true;
  }

  void stamp_cleared(Node &node, const Node *parent,
                     const float *intermediates) const {
    for (int i = 0; i < kNumTees; i++) {
      node.cleared[i] = parent ? parent->cleared[i] : false;
      if (tee_in_exit(node.pose, i))
        node.cleared[i] = true;
    }
    if (!intermediates)
      return;
    for (int t = 0; t < timesteps; t++) {
      const float *s = intermediates + t * n_dims;
      for (int i = 0; i < kNumTees; i++) {
        if (tee_in_exit(s, i))
          node.cleared[i] = true;
      }
    }
  }

  float h_cleared(const float *pose, const bool *cleared) const {
    const float gx = 0.5f * (exit_x0 + exit_x1);
    const float gy = 0.5f * (exit_y0 + exit_y1);
    float dist = 0.f;
    for (int i = 0; i < kNumTees; i++) {
      if (cleared[i])
        continue;
      float cx, cy;
      tee_cog(pose, i, cx, cy);
      const float dx = cx - gx;
      const float dy = cy - gy;
      dist += std::sqrt(dx * dx + dy * dy);
    }
    return max_agent_vel > 0.f ? dist / max_agent_vel : 0.f;
  }

  std::shared_ptr<Node> create_Node(float *pose) {
    auto node = std::make_shared<Node>(pose, nullptr, nullptr, 0, resolution,
                                       tolerance, division_factor,
                                       timesteps, local_controllability_radius,
                                       time_direction);
    stamp_cleared(*node, nullptr, nullptr);
    return node;
  }

  float compute_near_meet_distance(float *pose1, float *pose2) {
    return heuristic(pose1, pose2);
  }

  void copy_active_world(std::vector<float> &out) const {
    out.clear();
    if (world_rows.empty() || world_stride <= 0) {
      return;
    }
    int n = world_stride;
    if (n > static_cast<int>(world_rows.size())) {
      n = static_cast<int>(world_rows.size());
    }
    out.assign(world_rows.data(), world_rows.data() + n);
  }

  // Goal pose and the wall row. A different start of the same slot stays in.
  void filter_trajectories(const std::vector<std::vector<float>> &stored_goals,
                           const std::vector<std::vector<float>> &stored_worlds,
                           const float *start, const float *goal,
                           std::vector<uint8_t> &keep) const {
    (void)start;
    std::vector<float> world;
    copy_active_world(world);
    const std::vector<float> no_world;
    const int n = static_cast<int>(stored_goals.size());
    if (static_cast<int>(keep.size()) != n) {
      keep.assign(n, 1);
    }
    for (int i = 0; i < n; ++i) {
      const std::vector<float> &stored_world =
          i < static_cast<int>(stored_worlds.size()) ? stored_worlds[i]
                                                     : no_world;
      keep[i] = traj_matches_problem(goal, tolerance, near_meet_.angular_dims,
                                     stored_goals[i], stored_world, world)
                    ? 1
                    : 0;
    }
  }

  void solve_2pBVP(
      const std::vector<std::pair<std::shared_ptr<Node>, std::shared_ptr<Node>>>
          &pairs,
      std::vector<bool> &valid,
      std::vector<std::vector<float>> &trajectories) {
    near_meet_.solve(
        pairs, valid, trajectories,
        [this](const std::vector<float *> &states, std::vector<bool> &results) {
          check_validity_batched(states, results);
        },
        [this](const float *states, const float *controls, int n_shoot,
               int n_rollouts, int steps, int n_c, float *final_poses,
               uint8_t *ok) {
          const int n_samples = n_shoot * n_rollouts;
          const int ctrl_stride = steps * n_c;
#pragma omp parallel for schedule(static)
          for (int s = 0; s < n_samples; ++s) {
            const int meet = s / n_rollouts;
            std::vector<float> inter(static_cast<size_t>(steps) * n_dims);
            float pen_inc = 0.f;
            float peak_force = 0.f;
            float *out = final_poses + static_cast<size_t>(s) * n_dims;
            pusht_multi_physics::step_from_snapshot(
                states + static_cast<size_t>(meet) * n_dims,
                controls + static_cast<size_t>(s) * ctrl_stride, out, n_substeps,
                inter.data(), max_agent_vel, max_agent_force, &pen_inc, &peak_force, walls_,
                n_walls_, close_right);
            ok[s] = rollout_valid(out, inter.data(), pen_inc, peak_force) ? 1 : 0;
          }
        },
        n_cont, timesteps, mpc_solve_tolerance);
  }

  // The mpc edge. It replaces the edge into source, so the control is
  // integrated from source->parent. An empty list is a parentless source
  // already inside tolerance.
  MeetEdge realize_meet(const std::shared_ptr<Node> &source,
                        const std::shared_ptr<Node> &target,
                        const std::vector<float> &controls) const {
    MeetEdge edge;
    if (!source || !target) {
      return edge;
    }
    if (controls.empty()) {
      edge.ok = true;
      edge.arrival = source->time;
      return edge;
    }
    if (timesteps <= 0 ||
        static_cast<int>(controls.size()) != timesteps * n_cont) {
      return edge;
    }
    const std::shared_ptr<Node> origin = source->parent ? source->parent : source;
    std::vector<float> inter(static_cast<size_t>(timesteps) * n_dims);
    float final_pose[n_dims];
    float pen_inc = 0.f;
    float peak_force = 0.f;
    pusht_multi_physics::step_from_snapshot(
        origin->pose, controls.data(), final_pose, n_substeps, inter.data(),
        max_agent_vel, max_agent_force, &pen_inc, &peak_force, walls_, n_walls_, close_right);
    if (!rollout_valid(final_pose, inter.data(), pen_inc, peak_force) ||
        !near_meet_.within_tolerance(final_pose, target->pose,
                                    mpc_solve_tolerance)) {
      return edge;
    }
    edge.poses = std::move(inter);
    edge.controls = controls;
    edge.cost = edge_cost;
    edge.times.resize(timesteps);
    fill_substep_times(edge.times.data(), origin->time,
                       static_cast<float>(pusht_multi_physics::kDt), timesteps);
    edge.arrival = edge.times.back();
    edge.ok = true;
    return edge;
  }

  // Default calls sampling::sample_goal_region. Override to replace the sampler.
  virtual std::vector<std::shared_ptr<Node>>
  sample_goals(std::shared_ptr<Node> start, std::shared_ptr<Node> goal) {
    return sampling::default_sample_goals(this, std::move(start), std::move(goal));
  }

  float distance(float *pose, float *goal) { return heuristic(pose, goal); }

  static float wrap_angle(float d) {
    while (d > float(M_PI))
      d -= 2.f * float(M_PI);
    while (d < -float(M_PI))
      d += 2.f * float(M_PI);
    return d;
  }

  // Body xy plus a small angle term (40 px per radian), same scale single-T used.
  // Without the angle term the search sits near the goal pose and misses epsilon.
  // One pusher and one T (pusht_goal's state layout: the pusher at 0-1, the T at 2-4, its velocity at 7-9): the
  // tree labeler's bound (pusht_goal::rearrange_bound, to the cell centre): approach time plus the larger of
  // translation and rotation time. Other layouts (several pushers or T): the indexed sum below.
  float h_rearrange(const float *pose, const float *goal) const {
    if (h_admissible)
      return h_bound(pose, goal);
    if (h_adaptive_form)
      return h_adaptive(pose, goal);
    if constexpr (kNumAgents == 1 && kNumTees == 1)
      return pusht_goal::rearrange_bound(pose, goal, epsilon, max_agent_vel, false);
    else
      return h_rearrange_sum(pose, goal);
  }
  float h_rearrange_sum(const float *pose, const float *goal) const {
    float dist = 0.f;
    for (int i = 0; i < kNumTees; i++) {
      const int b = pusht_multi_physics::tee_pose(i);
      const float dx = pose[b] - goal[b];
      const float dy = pose[b + 1] - goal[b + 1];
      const float dth = wrap_angle(pose[b + 2] - goal[b + 2]);
      dist += std::sqrt(dx * dx + dy * dy) + 40.f * std::fabs(dth);
    }
    return max_agent_vel > 0.f ? dist / max_agent_vel : 0.f;
  }

  // mj_pusht planar::approach_time (#26) with every pusher as a source: the shortest time for a pusher, at
  // max_agent_vel, to touch a T not at its goal (done[i] false), possibly through a chain of Ts. Gaps are lower
  // bounds on surface distance from enclosing disks (the pusher's radius; for a T a disk of pusht_goal::kDiskR
  // centred pusht_goal::kDiskY along its stem). A T already moving is reached at time 0. 0 when every T is done.
  float approach_time(const float *pose, const bool *done) const {
    constexpr int n = kNumAgents + kNumTees;
    float cx[n], cy[n], r[n], t[n];
    for (int i = 0; i < kNumAgents; i++) {
      const int p = pusht_multi_physics::agent_pose(i);
      cx[i] = pose[p];
      cy[i] = pose[p + 1];
      r[i] = float(pusht_multi_physics::kAgentRadius);
      t[i] = 0.f;
    }
    for (int i = 0; i < kNumTees; i++) {
      const int b = pusht_multi_physics::tee_pose(i), v = pusht_multi_physics::tee_vel(i), k = kNumAgents + i;
      cx[k] = pose[b] - std::sin(pose[b + 2]) * pusht_goal::kDiskY;
      cy[k] = pose[b + 1] + std::cos(pose[b + 2]) * pusht_goal::kDiskY;
      r[k] = pusht_goal::kDiskR;
      const bool moving = std::fabs(pose[v]) > pusht_goal::kMovingV ||
                          std::fabs(pose[v + 1]) > pusht_goal::kMovingV ||
                          std::fabs(pose[v + 2]) > pusht_goal::kMovingW;
      t[k] = moving ? 0.f : INFINITY;
    }
    const float s = max_agent_vel > 0.f ? max_agent_vel : INFINITY;
    for (int round = 0; round < n - 1; round++) // Bellman-Ford over the bodies
      for (int i = 0; i < n; i++) {
        if (!std::isfinite(t[i]))
          continue;
        for (int j = kNumAgents; j < n; j++) {
          const float gap = std::max(0.f, std::hypot(cx[i] - cx[j], cy[i] - cy[j]) - r[i] - r[j]);
          t[j] = std::min(t[j], t[i] + gap / s);
        }
      }
    float best = INFINITY;
    bool any = false;
    for (int i = 0; i < kNumTees; i++)
      if (!done[i]) {
        best = std::min(best, t[kNumAgents + i]);
        any = true;
      }
    return any && std::isfinite(best) ? best : 0.f;
  }

  // Admissible bound (h_admissible): approach_time plus the largest remaining move over the Ts not at their
  // goal. No T moves before a pusher reaches it, and each T then needs its own move. A T's move is the larger of
  // its distance to the goal box over h_tee_vel and its yaw error beyond the goal box at max_agent_vel / 40 rad/s
  // (translation and rotation happen at once). One pusher, one T and h_tee_vel = max_agent_vel give
  // pusht_goal::rearrange_bound with to_box true.
  float h_bound(const float *pose, const float *goal) const {
    if (!(max_agent_vel > 0.f))
      return 0.f;
    bool done[kNumTees];
    float move = 0.f;
    for (int i = 0; i < kNumTees; i++) {
      done[i] = tee_at_goal(pose, goal, i);
      const int b = pusht_multi_physics::tee_pose(i);
      const float dx = std::max(0.f, std::fabs(pose[b] - goal[b]) - epsilon[b]);
      const float dy = std::max(0.f, std::fabs(pose[b + 1] - goal[b + 1]) - epsilon[b + 1]);
      const float dth = std::max(0.f, std::fabs(wrap_angle(pose[b + 2] - goal[b + 2])) - epsilon[b + 2]);
      move = std::max(move, std::max(std::sqrt(dx * dx + dy * dy) / h_tee_vel,
                                     pusht_goal::kYawPxPerRad * dth / max_agent_vel));
    }
    return approach_time(pose, done) + move;
  }

  // The adaptive heuristic (f_ada = g + h_ada), mj_pusht's #26 default: not admissible.
  float h_adaptive(const float *pose, const float *goal) const {
    bool done[kNumTees];
    for (int i = 0; i < kNumTees; i++)
      done[i] = tee_at_goal(pose, goal, i);
    float h = h_ada_weight * h_rearrange_sum(pose, goal);
    if (h_ada_approach_weight > 0.f)
      h += h_ada_approach_weight * approach_time(pose, done);
    return h;
  }

  // Adaptive IGHA* (Environments/README.md): Succ sets f_ada for the rearrange objective.
  bool has_adaptive_heuristic() const { return rearrange; }

  bool tee_at_goal(const float *pose, const float *goal, int tee) const {
    const int b = pusht_multi_physics::tee_pose(tee);
    // At rest too (mj_pusht planar::tee_at_rest): the T velocity entries of epsilon.
    const int v = pusht_multi_physics::tee_vel(tee);
    return std::fabs(pose[b] - goal[b]) < epsilon[b] &&
           std::fabs(pose[b + 1] - goal[b + 1]) < epsilon[b + 1] &&
           std::fabs(wrap_angle(pose[b + 2] - goal[b + 2])) < epsilon[b + 2] &&
           std::fabs(pose[v]) < epsilon[v] && std::fabs(pose[v + 1]) < epsilon[v + 1] &&
           std::fabs(pose[v + 2]) < epsilon[v + 2];
  }

  // Clear: a tee counts as cleared only if the whole tee is in the exit box
  // now. Successors set f from Node::cleared, which also remembers a past
  // entry. Rearrange: distance of each tee body to its goal pose.
  float heuristic(float *pose, float *goal) {
    if (rearrange)
      return h_rearrange(pose, goal);
    bool now[kNumTees];
    for (int i = 0; i < kNumTees; i++)
      now[i] = tee_in_exit(pose, i);
    return h_cleared(pose, now);
  }

  bool reached_goal_region(std::shared_ptr<Node> v, std::shared_ptr<Node> goal) {
    if (!rearrange) {
      for (int i = 0; i < kNumTees; i++) {
        if (!v->cleared[i])
          return false;
      }
      return true;
    }
    for (int i = 0; i < kNumTees; i++) {
      if (!tee_at_goal(v->pose, goal->pose, i))
        return false;
    }
    return true;
  }

  bool finite_pose(const float *pose) const {
    for (int i = 0; i < hash_dims; i++) {
      if (!std::isfinite(pose[i]))
        return false;
    }
    return true;
  }

  bool in_agent_workspace(const float *pose) const {
    for (int i = 0; i < kNumAgents; i++) {
      const int p = pusht_multi_physics::agent_pose(i);
      if (pose[p] < workspace_lo || pose[p] > agent_x_hi ||
          pose[p + 1] < workspace_lo || pose[p + 1] > workspace_hi)
        return false;
      if (split_agents && kNumAgents == 2 &&
          (i == 0 ? pose[p + 1] < agent_y_split : pose[p + 1] > agent_y_split))
        return false;
    }
    if (kNumAgents == 2 && min_agent_sep > 0.f) {
      const int p0 = pusht_multi_physics::agent_pose(0);
      const int p1 = pusht_multi_physics::agent_pose(1);
      const float dx = pose[p0] - pose[p1];
      const float dy = pose[p0 + 1] - pose[p1 + 1];
      if (dx * dx + dy * dy < min_agent_sep * min_agent_sep)
        return false;
    }
    return true;
  }

  bool valid_at(float *pose, const pusht_multi_physics::WallSpec *walls,
                int n_walls) {
    if (!finite_pose(pose) || !in_agent_workspace(pose))
      return false;
    if (!rearrange) {
      for (int i = 0; i < kNumTees; i++) {
        if (tee_in_exit(pose, i))
          return false;
      }
    }
    return !pusht_multi_physics::overlaps_forbidden(pose, walls, n_walls,
                                                   close_right, start_overlap_px);
  }

  bool check_validity_single(float *pose) {
    return valid_at(pose, walls_, n_walls_);
  }

  void check_validity(float *start, float *goal, bool *result) {
    result[0] = check_validity_single(start);
    result[1] = check_validity_single(goal);
  }

  void check_validity_batched(const std::vector<float *> &states,
                              std::vector<bool> &results) {
    const int n = static_cast<int>(states.size());
    results.resize(n);
    const bool per_row =
        world_is_batch && world_stride > 0 &&
        static_cast<int>(world_rows.size()) == world_stride * n;
    std::vector<char> ok(n, 0);
    // read_walls throws when a row holds more than kMaxWalls segments. An exception
    // inside the OpenMP loop terminates the process, so parse every row here first.
    if (per_row) {
      for (int i = 0; i < n; i++) {
        pusht_multi_physics::WallSpec row[pusht_multi_physics::kMaxWalls];
        read_walls(world_rows.data() + i * world_stride, world_stride, row);
      }
    }
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
      pusht_multi_physics::WallSpec row[pusht_multi_physics::kMaxWalls];
      int n_row = n_walls_;
      const pusht_multi_physics::WallSpec *use = walls_;
      if (per_row) {
        n_row = read_walls(world_rows.data() + i * world_stride, world_stride,
                           row);
        use = row;
      }
      ok[i] = valid_at(states[i], use, n_row) ? 1 : 0;
    }
    for (int i = 0; i < n; i++)
      results[i] = ok[i] != 0;
  }

  // Uncleared tee this agent is touching, else the nearest uncleared tee.
  int select_tee(const Node &node, const float *goal_pose, int agent) const {
    const float *p = node.pose;
    const int ap = pusht_multi_physics::agent_pose(agent);
    int best = -1;
    float best_score = -1e30f;
    for (int i = 0; i < kNumTees; i++) {
      if (rearrange) {
        if (goal_pose && tee_at_goal(p, goal_pose, i))
          continue;
      } else if (node.cleared[i]) {
        continue;
      }
      const int tp = pusht_multi_physics::tee_pose(i);
      float pen = 0.f;
      pusht_qs::Vec2 nrm, contact, cog;
      const bool hit = pusht_qs::deepest_contact(
          {p[ap], p[ap + 1]}, {p[tp], p[tp + 1]}, p[tp + 2], pen, nrm, contact,
          cog);
      const float dx = p[ap] - p[tp];
      const float dy = p[ap + 1] - p[tp + 1];
      const float score = hit ? pen : -std::sqrt(dx * dx + dy * dy);
      if (score > best_score) {
        best_score = score;
        best = i;
      }
    }
    return best < 0 ? 0 : best;
  }

  // The actions of one successor expansion: for each agent, its single-pusher ring (Coulomb cone on
  // contact, uniform off contact) plus a hold, with every other agent commanded to hold.
  // Appends n_succ actions of n_cont floats each.
  void gen_actions(const std::shared_ptr<Node> &node,
                   const std::shared_ptr<Node> &goal,
                   std::vector<float> &actions) {
    const float mu = pusht_multi_physics::contact_friction_mu();
    for (int agent = 0; agent < kNumAgents; agent++) {
      const int tee = select_tee(*node, goal->pose, agent);
      const int tp = pusht_multi_physics::tee_pose(tee);
      const int ap = pusht_multi_physics::agent_pose(agent);
      float ring_pose[5] = {node->pose[ap], node->pose[ap + 1], node->pose[tp],
                            node->pose[tp + 1], node->pose[tp + 2]};
      std::vector<float> ring;
      for (float r : action_radii)
        pusht_qs::append_qs_ring_targets(ring_pose, r, n_directions,
                                         workspace_lo, workspace_hi, mu, ring);
      ring.push_back(node->pose[tp]);
      ring.push_back(node->pose[tp + 1]);
      const int n_ring = int(ring.size()) / 2;
      for (int k = 0; k < n_ring; k++) {
        for (int j = 0; j < kNumAgents; j++) {
          if (j == agent) {
            actions.push_back(ring[2 * k]);
            actions.push_back(ring[2 * k + 1]);
          } else {
            const int jp = pusht_multi_physics::agent_pose(j);
            actions.push_back(node->pose[jp]);
            actions.push_back(node->pose[jp + 1]);
          }
        }
      }
    }
  }

  // Whether a rolled-out edge is usable: finite, inside the workspace at the end and along the whole
  // edge (the half-plane and separation limits hold along it), and within the penetration and force
  // limits.
  bool rollout_valid(const float *out, const float *inter, float pen_inc,
                     float peak_force) const {
    bool path_ok = finite_pose(out) && in_agent_workspace(out);
    for (int t = 0; path_ok && t < timesteps; t++)
      path_ok = in_agent_workspace(inter + t * n_dims);
    (void)peak_force;  // no force test: the joint that drives the pusher caps its force
    return path_ok && pen_inc <= max_penetration_px;
  }

  // The child node for one valid edge: state ns, the substep states inter, and the action that made it.
  std::shared_ptr<Node> make_neighbor(const std::shared_ptr<Node> &node,
                                      const std::shared_ptr<Node> &goal,
                                      const float *action, const float *ns,
                                      const float *inter) {
    float ctrl[n_cont];
    memcpy(ctrl, action, n_cont * sizeof(float));
    float *controls_seq = new float[timesteps * n_cont];
    for (int t = 0; t < timesteps; t++)
      memcpy(&controls_seq[t * n_cont], ctrl, n_cont * sizeof(float));
    std::vector<float> substep_times(timesteps);
    fill_substep_times(substep_times.data(), node->time,
                       static_cast<float>(pusht_multi_physics::kDt), timesteps);
    auto neighbor = std::make_shared<Node>(
        ns, inter, node, node->g + edge_cost, resolution, tolerance, division_factor, timesteps, local_controllability_radius,
        time_direction, controls_seq, substep_times.data());
    delete[] controls_seq;
    stamp_cleared(*neighbor, node.get(), inter);
    neighbor->f =
        neighbor->g + (rearrange
                           ? h_rearrange(neighbor->pose, goal->pose)
                           : h_cleared(neighbor->pose, neighbor->cleared));
    neighbor->f_ada = want_f_ada ? neighbor->g + h_adaptive(neighbor->pose, goal->pose) : neighbor->f;
    return neighbor;
  }

  std::vector<std::shared_ptr<Node>> Succ(std::shared_ptr<Node> node,
                                          std::shared_ptr<Node> goal) {
    std::vector<std::shared_ptr<Node>> neighbors;
    neighbors.reserve(n_succ);

    std::vector<float> actions;
    actions.reserve(n_succ * n_cont);
    gen_actions(node, goal, actions);

    const int n_actions = int(actions.size()) / n_cont;
    std::vector<float> next_states(n_actions * n_dims);
    std::vector<float> intermediates(n_actions * timesteps * n_dims);
    std::vector<char> valid(n_actions, 0);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < n_actions; i++) {
      float out[n_dims];
      float pen_inc = 0.f;
      float peak_force = 0.f;
      float *inter = &intermediates[i * timesteps * n_dims];
      pusht_multi_physics::step_from_snapshot(
          node->pose, &actions[i * n_cont], out, n_substeps, inter,
          max_agent_vel, max_agent_force, &pen_inc, &peak_force, walls_, n_walls_, close_right);
      memcpy(&next_states[i * n_dims], out, n_dims * sizeof(float));
      valid[i] = rollout_valid(out, inter, pen_inc, peak_force) ? 1 : 0;
    }

    for (int i = 0; i < n_actions; i++) {
      if (!valid[i])
        continue;
      neighbors.push_back(make_neighbor(
          node, goal, &actions[i * n_cont], &next_states[i * n_dims],
          &intermediates[i * timesteps * n_dims]));
    }
    progress_counters.count(1, neighbors.size());
    return neighbors;
  }

  void ensure_batch_capacity(int /*max_batch*/) {}

  std::vector<std::vector<std::shared_ptr<Node>>>
  Succ_batched(const std::vector<std::shared_ptr<Node>> &nodes,
               std::shared_ptr<Node> goal) {
    std::vector<std::vector<std::shared_ptr<Node>>> results;
    results.reserve(nodes.size());
    for (const auto &node : nodes)
      results.push_back(Succ(node, goal));
    return results;
  }

  torch::Tensor convert_node_list_to_path_tensor(
      std::vector<std::shared_ptr<Node>> node_list) {
    return path_tensor_from_edges(node_list, timesteps);
  }

  torch::Tensor convert_node_list_to_controls_tensor(
      std::vector<std::shared_ptr<Node>> node_list) {
    return controls_tensor_from_edges(node_list, timesteps);
  }
};

#define IGHASTAR_RESTORE_NODE(env, node) \
  (env)->stamp_cleared((node), (node).parent.get(), (node).intermediate_poses)
#define IGHASTAR_STAMP_WORLD(env, dest) (env)->copy_active_world(dest)

// Open-loop Chipmunk step. target is one xy per agent.
// Returns [state, penetration increase, peak agent force].
// world is one row: [n, x1, y1, x2, y2, ...]. close_right adds the box wall at x=506.
#define IGHASTAR_HAS_PUSHT_MULTI_STEP
inline torch::Tensor pusht_multi_step(torch::Tensor state, torch::Tensor world,
                                      torch::Tensor target, int n_substeps,
                                      bool close_right, double max_agent_vel,
                                      double max_agent_force) {
  auto s = state.to(torch::kCPU).to(torch::kFloat32).contiguous().view({-1});
  if (s.size(0) < pusht_multi_physics::kStateDim)
    throw std::runtime_error("pusht_multi_step: state is short");
  auto tgt = target.to(torch::kCPU).to(torch::kFloat32).contiguous().view({-1});
  if (tgt.size(0) < n_cont)
    throw std::runtime_error("pusht_multi_step: target needs one xy per agent");
  float in[pusht_multi_physics::kStateDim];
  float tgt_xy[n_cont];
  std::memcpy(in, s.data_ptr<float>(), sizeof(in));
  std::memcpy(tgt_xy, tgt.data_ptr<float>(), sizeof(tgt_xy));

  pusht_multi_physics::WallSpec walls[pusht_multi_physics::kMaxWalls];
  int n = 0;
  if (world.defined() && world.numel() > 0) {
    auto w = world.to(torch::kCPU).to(torch::kFloat32).contiguous().view({-1});
    n = Environment::read_walls(w.data_ptr<float>(), static_cast<int>(w.size(0)),
                                walls);
  }
  if (n_substeps < 1)
    n_substeps = 1;
  if (n_substeps > 500)
    n_substeps = 500;
  float out[pusht_multi_physics::kStateDim];
  float pen = 0.f;
  float force = 0.f;
  pusht_multi_physics::step_from_snapshot(
      in, tgt_xy, out, n_substeps, nullptr, static_cast<cpFloat>(max_agent_vel),
      static_cast<cpFloat>(max_agent_force), &pen, &force, walls, n, close_right);
  auto result = torch::empty({pusht_multi_physics::kStateDim + 2},
                             torch::TensorOptions().dtype(torch::kFloat32));
  std::memcpy(result.data_ptr<float>(), out,
              sizeof(float) * pusht_multi_physics::kStateDim);
  result[pusht_multi_physics::kStateDim] = pen;
  result[pusht_multi_physics::kStateDim + 1] = force;
  return result;
}
