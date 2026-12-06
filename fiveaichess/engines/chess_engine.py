from fiveaichess.agents.minimax_agent import MinimaxAgent
from fiveaichess.utilities.combined_utility import CombinedUtility
from fiveaichess.utilities.nn_utility import NNUtility
from fiveaichess.utilities.nn_policy import NNPolicy
from fiveaichess.engines.uci_engine import UCIEngine


if __name__ == "__main__":
    # create your utility
    utility = NNUtility() # Was CombinedUtility()
    # create your agent
    agent = MinimaxAgent(utility, 15.0, policy=NNPolicy()) # policy network breaks ties in the move order (Phase 4)
    # create the engine
    engine = UCIEngine(agent)

    # run the engine (will loop until the game is done or exited)
    engine.run()