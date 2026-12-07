from fiveaichess.agents.minimax_agent import MinimaxAgent
from fiveaichess.utilities.combined_utility import CombinedUtility
from fiveaichess.utilities.nn_utility import NNUtility
from fiveaichess.utilities.nn_policy import NNPolicy
from fiveaichess.agents.think_controller import load_think_controller
from fiveaichess.engines.uci_engine import UCIEngine


if __name__ == "__main__":
    # create your utility
    utility = NNUtility() # Was CombinedUtility()
    # create your agent
    # Policy network breaks ties in the move order (Phase 4)
    # Think controller decides after every depth: play now or one ply deeper, up to 3 x the normal time (Phase 5)
    agent = MinimaxAgent(utility, 15.0, policy=NNPolicy(), controller=load_think_controller(), max_factor=3.0)
    # create the engine
    engine = UCIEngine(agent)

    # run the engine (will loop until the game is done or exited)
    engine.run()