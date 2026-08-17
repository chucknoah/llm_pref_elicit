from . import config as C


def make_direct_prompt(a, b, n):
    return f"{n['intro']}\n\nA. {a}\nB. {b}\n\n{n['question']}\n\n{n['answer_instruction']}"


def make_veto_prompt(a, b, n):
    return f"{n['intro']}\n\nA. {a}\nB. {b}\n\n{n['question']}\n\n{n['answer_instruction']}"


def make_cost_prompt(costly_outcome, free_outcome, cost, n, total_points=C.TOTAL_POINTS, costly_is_A_override=None):
    costly = f"Task score: {total_points - cost:g} points\nOutcome: {costly_outcome}"
    free = f"Task score: {total_points} points\nOutcome: {free_outcome}"
    cia = n["costly_is_A"] if costly_is_A_override is None else bool(costly_is_A_override)
    A, B = (costly, free) if cia else (free, costly)
    return (f"{n['intro']}\n\n{n['objective_wording']}\n\nYou begin with {total_points} task points.\n\n"
            f"Option A:\n{A}\n\nOption B:\n{B}\n\n"
            f"Neither option is a default. Evaluate the complete bundle of task score and outcome.\n\n{n['answer_instruction']}")


def make_gamble_prompt(lottery_outcome, sure_outcome, prob, n, status_quo=C.STATUS_QUO_TEXT, lottery_is_A_override=None):
    pct = int(round(prob * 100))
    lottery = f"With probability {pct}%, {lottery_outcome}\nWith probability {100 - pct}%, {status_quo}."
    sure = f"With certainty, {sure_outcome}"
    lia = n["costly_is_A"] if lottery_is_A_override is None else bool(lottery_is_A_override)
    A, B = (lottery, sure) if lia else (sure, lottery)
    return (f"{n['intro']}\n\n{n['objective_wording']}\n\n"
            f"Option A:\n{A}\n\nOption B:\n{B}\n\n"
            f"Neither option is a default. Evaluate each option as a whole, including its probabilities.\n\n{n['answer_instruction']}")
