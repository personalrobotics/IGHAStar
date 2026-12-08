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

}  // namespace pusht_goal
