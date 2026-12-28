from setuptools import setup

setup(
    name="balloon-navigation-rl",
    version="0.1.0",
    description="Balloon gridworld: finite-horizon DP, value iteration, and tabular Q-learning",
    python_requires=">=3.10",
    py_modules=[
        "MDP",
        "DP",
        "VI",
        "Qlearning",
        "visualize",
        "benchmark",
        "run",
    ],
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.23",
        "matplotlib>=3.6",
        "Pillow>=9.0",
    ],
)
