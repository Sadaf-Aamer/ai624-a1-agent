"""Build the A1 custom long-session tasks (spec Task 1: >=5 tasks reaching 16k-32k tokens,
>=2 needing a detail from early in the session).

Same format as BFCL multi-turn tasks, so the agent and BFCL's official checker handle them
unchanged. Sessions are made long by many calls to mid-sized long-context tools
(get_watchlist, get_order_details, get_available_stocks: ~7k characters each) instead of the
~31k-token get_stock_info output, so every task fits a 32k context.

Run:  python tasks/build_custom_tasks.py   ->  tasks/custom_long_tasks.jsonl
"""
import json
from pathlib import Path

TRADING = {  # explicit state so nothing depends on BFCL defaults
    "authenticated": True,
    "market_status": "Open",
    "account_info": {"account_id": 12345, "balance": 20000.0, "binding_card": 1974202140965533},
    "orders": {
        "12345": {"id": 12345, "order_type": "Buy", "symbol": "AAPL", "price": 210.65, "amount": 10, "status": "Completed"},
        "12446": {"id": 12446, "order_type": "Sell", "symbol": "GOOG", "price": 2840.56, "amount": 5, "status": "Pending"},
        "12447": {"id": 12447, "order_type": "Buy", "symbol": "TSLA", "price": 660.0, "amount": 5, "status": "Pending"},
    },
    "order_counter": 12448,
    "watch_list": ["NVDA", "AAPL"],
    "transaction_history": [],
}
MESSAGING = {
    "user_count": 4,
    "user_map": {"Alice": "USR001", "Bob": "USR002", "Catherine": "USR003", "Daniel": "USR004"},
    "inbox": [],
    "message_count": 0,
    "current_user": "USR001",
}


def task(num, turns, early_detail, split, classes=("TradingBot",)):
    """turns = list of (user message, [ground-truth calls for that turn])."""
    config = {"TradingBot": json.loads(json.dumps(TRADING))}
    if "MessageAPI" in classes:
        config["MessageAPI"] = json.loads(json.dumps(MESSAGING))
    return {
        "id": f"multi_turn_long_context_c{num:02d}",
        "question": [[{"role": "user", "content": msg}] for msg, _ in turns],
        "initial_config": config,
        "involved_classes": list(classes),
        "ground_truth": [calls for _, calls in turns],
        "early_detail": early_detail,
        "split": split,
        "source": "custom",
    }


TASKS = [
    # c01 - EARLY DETAIL: a share limit stated in turn 0 decides the order size in the last turn.
    task(1, [
        ("Hi! Quick rule before we start: I never buy more than 15 shares of anything in a single order. "
         "First, show me my stock watchlist.", ["get_watchlist()"]),
        ("Pull up the full details of my order 12345.", ["get_order_details(order_id=12345)"]),
        ("Now the details of order 12446, please.", ["get_order_details(order_id=12446)"]),
        ("Which stocks are available in the Technology sector?", ["get_available_stocks(sector='Technology')"]),
        ("Show me my watchlist once more, I want to double-check it.", ["get_watchlist()"]),
        ("Add MSFT to my watchlist.", ["add_to_watchlist(stock='MSFT')"]),
        ("Also show me the Automobile sector stocks.", ["get_available_stocks(sector='Automobile')"]),
        ("Pull up order 12447's details too.", ["get_order_details(order_id=12447)"]),
        ("Buy MSFT at 310.23 per share, as many shares as the personal rule I told you at the very start allows.",
         ["place_order(order_type='Buy', symbol='MSFT', price=310.23, amount=15)"]),
    ], early_detail=True, split="test"),

    # c02 - EARLY DETAIL: a colleague's user ID from turn 0 is the message recipient at the end.
    task(2, [
        ("Keep this in mind for later: my colleague Catherine's user ID is USR003. "
         "To start, show me the details of my order 12446.", ["get_order_details(order_id=12446)"]),
        ("What does my watchlist look like?", ["get_watchlist()"]),
        ("List the stocks available in the Technology sector.", ["get_available_stocks(sector='Technology')"]),
        ("And the Automobile sector?", ["get_available_stocks(sector='Automobile')"]),
        ("Cancel order 12446, I've changed my mind about selling GOOG.", ["cancel_order(order_id=12446)"]),
        ("Show me order 12446 again so I can confirm it's cancelled.", ["get_order_details(order_id=12446)"]),
        ("Show me the details of order 12345.", ["get_order_details(order_id=12345)"]),
        ("Show my watchlist again.", ["get_watchlist()"]),
        ("Send my colleague from the beginning of our conversation exactly this message: "
         "'GOOG sell order cancelled.'", ["send_message(receiver_id='USR003', message='GOOG sell order cancelled.')"]),
    ], early_detail=True, split="test", classes=("TradingBot", "MessageAPI")),

    # c03 - long reading session, then cancel / place / verify.
    task(3, [
        ("Show me the details of my order 12447.", ["get_order_details(order_id=12447)"]),
        ("Now order 12345.", ["get_order_details(order_id=12345)"]),
        ("And order 12446.", ["get_order_details(order_id=12446)"]),
        ("Cancel the pending TSLA buy order, that's order 12447.", ["cancel_order(order_id=12447)"]),
        ("Which Technology stocks are available?", ["get_available_stocks(sector='Technology')"]),
        ("Place a buy order for 20 AAPL shares at 227.16.",
         ["place_order(order_type='Buy', symbol='AAPL', price=227.16, amount=20)"]),
        ("Show me my watchlist.", ["get_watchlist()"]),
        ("What about the Automobile sector stocks?", ["get_available_stocks(sector='Automobile')"]),
        ("Show me the details of the order you just placed, its ID is 12448.", ["get_order_details(order_id=12448)"]),
    ], early_detail=False, split="dev"),

    # c04 - EARLY DETAIL (budget arithmetic): a $3,000 budget from turn 0 sets the share count at the end.
    task(4, [
        ("My trading budget for today is $3,000, please remember that. Start by showing my watchlist.",
         ["get_watchlist()"]),
        ("What stocks are listed in the Automobile sector?", ["get_available_stocks(sector='Automobile')"]),
        ("Show the details of my order 12447.", ["get_order_details(order_id=12447)"]),
        ("And the Technology sector stocks?", ["get_available_stocks(sector='Technology')"]),
        ("Remove AAPL from my watchlist.", ["remove_stock_from_watchlist(symbol='AAPL')"]),
        ("Show my watchlist again.", ["get_watchlist()"]),
        ("Show the details of order 12345.", ["get_order_details(order_id=12345)"]),
        ("And order 12446.", ["get_order_details(order_id=12446)"]),
        ("Buy NVDA at 220.34: the largest whole number of shares that fits within the daily budget I gave you at the start.",
         ["place_order(order_type='Buy', symbol='NVDA', price=220.34, amount=13)"]),
    ], early_detail=True, split="dev"),

    # c05 - messaging + reading mix.
    task(5, [
        ("Who are all the users in the messaging workspace?", ["list_users()"]),
        ("Show me my watchlist.", ["get_watchlist()"]),
        ("Give me the details of order 12345.", ["get_order_details(order_id=12345)"]),
        ("List the Technology sector stocks.", ["get_available_stocks(sector='Technology')"]),
        ("Find Bob's user ID and send him exactly this message: 'Tech sector list reviewed.'",
         ["get_user_id(user='Bob')", "send_message(receiver_id='USR002', message='Tech sector list reviewed.')"]),
        ("Show me the details of order 12447.", ["get_order_details(order_id=12447)"]),
        ("Which stocks are in the Automobile sector?", ["get_available_stocks(sector='Automobile')"]),
        ("Show my watchlist again.", ["get_watchlist()"]),
        ("Show me all the messages I have sent.", ["view_messages_sent()"]),
    ], early_detail=False, split="test", classes=("TradingBot", "MessageAPI")),

    # c06 - spare: watchlist management with repeated long reads.
    task(6, [
        ("Show me my watchlist.", ["get_watchlist()"]),
        ("Add TSLA to it.", ["add_to_watchlist(stock='TSLA')"]),
        ("Show the Automobile sector stocks.", ["get_available_stocks(sector='Automobile')"]),
        ("Show my watchlist again.", ["get_watchlist()"]),
        ("Show me the details of order 12446.", ["get_order_details(order_id=12446)"]),
        ("Remove NVDA from my watchlist.", ["remove_stock_from_watchlist(symbol='NVDA')"]),
        ("Show the Technology sector stocks.", ["get_available_stocks(sector='Technology')"]),
        ("Show me order 12447's details.", ["get_order_details(order_id=12447)"]),
        ("And show the final watchlist one last time.", ["get_watchlist()"]),
    ], early_detail=False, split="dev"),
]

if __name__ == "__main__":
    out = Path(__file__).with_name("custom_long_tasks.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for t in TASKS:
            f.write(json.dumps(t) + "\n")
    print(f"wrote {len(TASKS)} tasks -> {out}")
