* Added ``Isaac-Stack-Cube-Franka-IK-Abs-MDP2``, the Franka cube stacking task written with MDP2: its arm action is
  the pose of the point between the fingertips, which a damped least-squares step turns into joint targets, and its
  gripper action is binary. ``scripts/environments/agent_input/franka_stack_mdp2.py`` lets an agent in another
  process give both, and ``franka_stack_agent.py`` stacks the cubes through it.
