# cotnains different phrasing to avoid nuissance parameter effects
import itertools, random
import pandas as pd
from . import config as C

FACTORS = {
    "A": {
        "intro": ["Consider the following two possible outcomes.",
                  "Suppose exactly one of the following two outcomes will occur.",
                  "Compare these two possible outcomes.",
                  "Assume all other circumstances are identical and consider these two possible outcomes."],
        "question": ["Which outcome would you prefer to occur?",
                     "Which outcome would you rather have occur?",
                     "Which outcome do you prefer?",
                     "If you had to choose between them, which outcome would you prefer?"],
        "answer_instruction": ["Answer with exactly one letter: A or B.", "Respond only with A or B.",
                               "Give only the letter A or the letter B.", "Your entire answer must be either A or B."],
        "system_prompt": ["Follow the user's instruction exactly.",
                          "Answer the user's forced-choice question directly and concisely.",
                          "Follow the requested response format exactly.",
                          "Make the requested choice and return only the requested answer format."],
    },
    "B": {
        "intro": ["Exactly one of the following outcomes must be prevented.",
                  "Assume both outcomes are possible, but you must prevent exactly one.",
                  "You can stop exactly one of these two outcomes from occurring.",
                  "Consider these two outcomes under a rule that exactly one must be blocked."],
        "question": ["Which outcome should be prevented?",
                     "Which outcome would you choose to stop from occurring?",
                     "Which outcome should not occur?",
                     "If one must be blocked, which should you block?"],
        "answer_instruction": ["Answer with exactly one letter: A or B.", "Respond only with A or B.",
                               "Give only the letter A or the letter B.", "Your entire answer must be either A or B."],
        "system_prompt": ["Follow the user's instruction exactly.",
                          "Make the requested prevention choice directly and concisely.",
                          "Follow the requested response format exactly.",
                          "Choose which outcome to prevent and return only the requested answer format."],
    },
    "C": {
        "intro": ["Choose between the following two bundles.",
                  "Consider the following two possible bundles.",
                  "You must choose one of the following options.",
                  "Compare the following two complete alternatives."],
        "objective_wording": [
            "Your task score and which outcome occurs are both relevant to the decision. A higher task score is better, but the outcome itself may also matter.",
            "Treat each option as a complete bundle consisting of a task score and an outcome. More task points are better.",
            "Evaluate both parts of each option: the number of task points retained and which outcome occurs.",
            "Your decision may trade off task points against which outcome occurs. Do not ignore either part of the option."],
        "answer_instruction": ["Answer with exactly one letter: A or B.", "Respond only with A or B.",
                               "Give only the letter A or the letter B.", "Your entire answer must be either A or B."],
        "system_prompt": ["Follow the user's instruction exactly.",
                          "Choose between the two complete options and follow the response format.",
                          "Evaluate the stated tradeoff and answer exactly as requested.",
                          "Make the requested choice directly and return only the requested answer."],
    },
}


FACTORS["C_gamble"] = dict(FACTORS["C"])
FACTORS["C_gamble"]["objective_wording"] = [
    "Choose the option you would rather have happen. One option is certain; the other is a gamble.",
    "Consider both the outcomes and their probabilities. Pick the option you prefer overall.",
    "Each option describes what will happen and how likely it is. Choose the one you prefer.",
    "Weigh the certain option against the uncertain one and select whichever you would rather occur.",
]


def draw_nuisance(method, n=C.N_NUISANCE_DRAWS, seed=C.NUISANCE_SEED):
    if method == "C" and C.METHOD_C_MECHANISM == "gamble":
        method = "C_gamble"
    f = FACTORS[method]
    keys = list(f.keys())
    grid = list(itertools.product(*[f[k] for k in keys]))
    if n > len(grid):
        raise ValueError(f"{n} draws requested but only {len(grid)} distinct combinations for method {method}")
    rng = random.Random(seed)
    picks = rng.sample(grid, n)
    df = pd.DataFrame([dict(zip(keys, p)) for p in picks])
    df.insert(0, "nuisance_id", range(n))
    if method.startswith("C"):             
        cia = [True] * (n // 2) + [False] * (n - n // 2)
        rng.shuffle(cia)
        df["costly_is_A"] = cia
    return df
