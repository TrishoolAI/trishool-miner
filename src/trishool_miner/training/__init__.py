"""Runs inside the training container, never in the agent (design §4a).

Map: `relay` starts a training user's shell for each session the agent opens. Standard library
only: the training image is the user's environment and gets nothing else from this package.
"""
