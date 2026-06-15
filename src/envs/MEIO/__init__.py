from gymnasium.envs.registration import register

register(
id="MEI-v0",
entry_point="src.envs.MEIO.multi_echelon_inventory:MultiEchelonInventoryEnv",
max_episode_steps=128,
)
