class AgentRegistry:
    """
    Manual registry for all agents.

    Usage:
        # Register an agent
        registry.register("orchestrator", OrchestratorAgent())

        # Get an agent by name
        agent = registry.get("orchestrator")
        response = await agent.run(messages)

        # List all registered agents
        names = registry.list()
    """

    def __init__(self):
        self._agents: dict[str, object] = {}

    def register(self, name: str, agent: object) -> None:
        """Register an agent instance under a given name."""
        self._agents[name] = agent

    def get(self, name: str) -> object:
        """Retrieve a registered agent by name."""
        if name not in self._agents:
            available = ", ".join(self._agents.keys()) or "(none)"
            raise KeyError(
                f"Agent '{name}' not found. Available agents: {available}"
            )
        return self._agents[name]

    def list(self) -> list[str]:
        """Return names of all registered agents."""
        return list(self._agents.keys())


# Global registry instance — import this wherever you need agents
registry = AgentRegistry()
