#pragma once

// Push-T goal test and heuristics, shared by the planner and the tree labeler. The pose layout is pusht.h's
// State [10], which is also pusht_multi's with one T: ax ay, block x y yaw, avx avy, block vx vy w.
// Yaw is not part of the distance: the planner's block_distance leaves that term commented out.
// shortcut: a cell is kept by pusht_optimal (Ethan's test). Wire pusht_subopt in when a factor other than 1 is wanted.

#include <cmath>

#ifdef __CUDACC__
#define PUSHT_HD __host__ __device__
#else
#define PUSHT_HD
#endif

namespace pusht_goal {

constexpr float kCostTolerance = 1e-5f;
constexpr float kYawPxPerRad = 40.f;               // pusht_multi.h's yaw weight (40 px per radian)
constexpr float kAgentRadius = 15.f;               // pusht_multi_physics.h kAgentRadius
constexpr float kDiskY = 45.94f, kDiskR = 76.6f;   // mj_pusht approach_time: the T's enclosing disk
constexpr float kMovingV = 1.f, kMovingW = 0.01f;  // mj_pusht approach_time: a T already moving

PUSHT_HD inline bool is_finite(float x) {
#ifdef __CUDA_ARCH__
  return isfinite(x);
#else
  return std::isfinite(x);
#endif
}

PUSHT_HD inline float wrap_pi(float dth) {
  const float pi = 3.14159265358979323846f;
  while (dth > pi) dth -= 2.f * pi;
  while (dth < -pi) dth += 2.f * pi;
  return dth;
}

PUSHT_HD inline float block_distance(const float *pose, const float *goal) {
  float dx = pose[2] - goal[2];
  float dy = pose[3] - goal[3];
  return sqrtf(dx * dx + dy * dy);
}

PUSHT_HD inline float heuristic(const float *pose, const float *goal, float max_agent_vel) {
  return max_agent_vel > 0.f ? block_distance(pose, goal) / max_agent_vel : 0.f;
}

// Block x, y, yaw inside epsilon[2..4]. With at_rest (node_info goal_at_rest, default off), the block's
// velocity bvx, bvy, bw must also be inside epsilon[7..9]. Off, the test is pose-only, as before.
PUSHT_HD inline bool reached_goal(const float *pose, const float *goal, const float *epsilon,
                                  bool at_rest) {
  float dx = pose[2] - goal[2];
  float dy = pose[3] - goal[3];
  float dth = wrap_pi(pose[4] - goal[4]);
  bool pose_ok = fabsf(dx) < epsilon[2] && fabsf(dy) < epsilon[3] && fabsf(dth) < epsilon[4];
  return pose_ok && (!at_rest || (fabsf(pose[7]) < epsilon[7] && fabsf(pose[8]) < epsilon[8] &&
                                  fabsf(pose[9]) < epsilon[9]));
}

// mj_pusht planar::approach_time for one T: the time for the pusher (pose 0, 1) to touch the T's enclosing
// disk at max_agent_vel. 0 when the T is already moving or already at the (at-rest) goal.
PUSHT_HD inline float approach_time(const float *pose, const float *goal, const float *epsilon,
                                    float max_agent_vel) {
  if (!(max_agent_vel > 0.f) || reached_goal(pose, goal, epsilon, true)) return 0.f;
  if (fabsf(pose[7]) > kMovingV || fabsf(pose[8]) > kMovingV || fabsf(pose[9]) > kMovingW) return 0.f;
  float cx = pose[2] - sinf(pose[4]) * kDiskY;
  float cy = pose[3] + cosf(pose[4]) * kDiskY;
  float gap = sqrtf((pose[0] - cx) * (pose[0] - cx) + (pose[1] - cy) * (pose[1] - cy)) - kAgentRadius - kDiskR;
  return gap > 0.f ? gap / max_agent_vel : 0.f;
}

// pusht_multi's search heuristic for one T, and the tree labeler's bound: the pusher's approach time plus the
// larger of the T's translation time and rotation time (translation and rotation happen at the same time), at
// max_agent_vel and max_agent_vel / kYawPxPerRad rad/s. to_box measures them to the goal box (beyond the goal
// tolerance: a lower bound on a cell's best cost); with to_box false, to the cell centre (what the planner uses).
PUSHT_HD inline float rearrange_bound(const float *pose, const float *goal, const float *epsilon,
                                      float max_agent_vel, bool to_box = true) {
  if (!(max_agent_vel > 0.f)) return 0.f;
  const float ex = to_box ? epsilon[2] : 0.f, ey = to_box ? epsilon[3] : 0.f, eth = to_box ? epsilon[4] : 0.f;
  float dx = fmaxf(0.f, fabsf(pose[2] - goal[2]) - ex);
  float dy = fmaxf(0.f, fabsf(pose[3] - goal[3]) - ey);
  float dth = fmaxf(0.f, fabsf(wrap_pi(pose[4] - goal[4])) - eth);
  float move = fmaxf(sqrtf(dx * dx + dy * dy), kYawPxPerRad * dth) / max_agent_vel;
  return approach_time(pose, goal, epsilon, max_agent_vel) + move;
}

// True when the cell is covered and no unexpanded node has g + h below best_cost.
PUSHT_HD inline bool optimal(float best_cost, float min_f) {
  if (!(best_cost < 1e30f)) return false;
  float bound = best_cost * (1.f - kCostTolerance);
  return !(static_cast<double>(min_f) < static_cast<double>(bound));
}

PUSHT_HD inline float subopt(float best_cost, float min_f, float min_edge_cost) {
  float denom = min_f + min_edge_cost;
  return denom > 0.f ? best_cost / denom : INFINITY;
}

// Any number of pushers A and Ts T: pusht_multi's state layout, goal test and admissible bound. pusht_multi.h's
// search calls these, and the tree labeler includes this header, so both use one copy. The state is A pushers'
// xy, T Ts' x y yaw, then the same bodies' velocities (pusht_multi_physics.h).
namespace multi {

// h_bound's default T speed (node_info h_tee_vel unset), as a multiple of max_agent_vel. On 1,000 phys10k trees
// (918M edges) a T moved up to 92 px in one 0.33 s edge (279 px/s), faster than the pusher. At 2x, h_bound
// overestimated no best-path vertex and had no inconsistent edge (Control_based_planning_benchmarks,
// scripts/utils/admissibility_check.py); at 1x it overestimated on 5 of the 1,000 trees.
constexpr float kTeeVelPerAgentVel = 2.f;

template <int A, int T>
struct Layout {
  static constexpr int kStateDim = 4 * A + 6 * T;
  PUSHT_HD static constexpr int agent_pose(int i) { return 2 * i; }
  PUSHT_HD static constexpr int tee_pose(int i) { return 2 * A + 3 * i; }
  PUSHT_HD static constexpr int agent_vel(int i) { return 2 * A + 3 * T + 2 * i; }
  PUSHT_HD static constexpr int tee_vel(int i) { return 2 * A + 3 * T + 2 * A + 3 * i; }
};

// T `tee` at its goal: pose within epsilon of the goal's, and at rest (its velocity entries of epsilon).
template <int A, int T>
PUSHT_HD inline bool tee_at_goal(const float *pose, const float *goal, const float *epsilon, int tee) {
  const int b = Layout<A, T>::tee_pose(tee), v = Layout<A, T>::tee_vel(tee);
  return fabsf(pose[b] - goal[b]) < epsilon[b] && fabsf(pose[b + 1] - goal[b + 1]) < epsilon[b + 1] &&
         fabsf(wrap_pi(pose[b + 2] - goal[b + 2])) < epsilon[b + 2] && fabsf(pose[v]) < epsilon[v] &&
         fabsf(pose[v + 1]) < epsilon[v + 1] && fabsf(pose[v + 2]) < epsilon[v + 2];
}

// The rearrangement goal: every T at its goal.
template <int A, int T>
PUSHT_HD inline bool all_at_goal(const float *pose, const float *goal, const float *epsilon) {
  for (int i = 0; i < T; i++)
    if (!tee_at_goal<A, T>(pose, goal, epsilon, i))
      return false;
  return true;
}

// mj_pusht planar::approach_time (#26) with every pusher as a source: the shortest time for a pusher, at
// max_agent_vel, to touch a T not at its goal (done[i] false), possibly through a chain of Ts. Gaps are lower
// bounds on surface distance from enclosing disks (the pusher's radius; for a T a disk of kDiskR centred kDiskY
// along its stem). A T already moving is reached at time 0. 0 when every T is done.
template <int A, int T>
PUSHT_HD inline float approach_time(const float *pose, const bool *done, float max_agent_vel) {
  constexpr int n = A + T;
  float cx[n], cy[n], r[n], t[n];
  for (int i = 0; i < A; i++) {
    const int p = Layout<A, T>::agent_pose(i);
    cx[i] = pose[p];
    cy[i] = pose[p + 1];
    r[i] = kAgentRadius;
    t[i] = 0.f;
  }
  for (int i = 0; i < T; i++) {
    const int b = Layout<A, T>::tee_pose(i), v = Layout<A, T>::tee_vel(i), k = A + i;
    cx[k] = pose[b] - sinf(pose[b + 2]) * kDiskY;
    cy[k] = pose[b + 1] + cosf(pose[b + 2]) * kDiskY;
    r[k] = kDiskR;
    const bool moving = fabsf(pose[v]) > kMovingV || fabsf(pose[v + 1]) > kMovingV || fabsf(pose[v + 2]) > kMovingW;
    t[k] = moving ? 0.f : INFINITY;
  }
  const float s = max_agent_vel > 0.f ? max_agent_vel : INFINITY;
  for (int round = 0; round < n - 1; round++) // Bellman-Ford over the bodies
    for (int i = 0; i < n; i++) {
      if (!is_finite(t[i]))
        continue;
      for (int j = A; j < n; j++) {
        const float gap = fmaxf(0.f, hypotf(cx[i] - cx[j], cy[i] - cy[j]) - r[i] - r[j]);
        t[j] = fminf(t[j], t[i] + gap / s);
      }
    }
  float best = INFINITY;
  bool any = false;
  for (int i = 0; i < T; i++)
    if (!done[i]) {
      best = fminf(best, t[A + i]);
      any = true;
    }
  return any && is_finite(best) ? best : 0.f;
}

// Admissible bound (node_info h_admissible): approach_time plus the largest remaining move over the Ts not at
// their goal. No T moves before a pusher reaches it, and each T then needs its own move. A T's move is the larger
// of its distance to the goal box over h_tee_vel and its yaw error beyond the goal box at max_agent_vel /
// kYawPxPerRad rad/s (translation and rotation happen at once). One pusher, one T and h_tee_vel = max_agent_vel
// give rearrange_bound with to_box true.
template <int A, int T>
PUSHT_HD inline float h_bound(const float *pose, const float *goal, const float *epsilon, float max_agent_vel,
                              float h_tee_vel) {
  if (!(max_agent_vel > 0.f))
    return 0.f;
  bool done[T];
  float move = 0.f;
  for (int i = 0; i < T; i++) {
    done[i] = tee_at_goal<A, T>(pose, goal, epsilon, i);
    const int b = Layout<A, T>::tee_pose(i);
    const float dx = fmaxf(0.f, fabsf(pose[b] - goal[b]) - epsilon[b]);
    const float dy = fmaxf(0.f, fabsf(pose[b + 1] - goal[b + 1]) - epsilon[b + 1]);
    const float dth = fmaxf(0.f, fabsf(wrap_pi(pose[b + 2] - goal[b + 2])) - epsilon[b + 2]);
    move = fmaxf(move, fmaxf(sqrtf(dx * dx + dy * dy) / h_tee_vel, kYawPxPerRad * dth / max_agent_vel));
  }
  return approach_time<A, T>(pose, done, max_agent_vel) + move;
}

}  // namespace multi

}  // namespace pusht_goal
