# Tool contracts

Tier: 0 = read · 1 = hold (reversible) · 2 = confirm/pay (needs human approval)

| Tool | Agent | Tier | Input | Output |
|---|---|---|---|---|
| `search_flights` | Flights | 0 | `origin, dest, date, max_price?` | `list[Flight]` (max 5) |
| `hold_flight` | Flights | 1 | `flight_id, idempotency_key` | `Hold{hold_id, expires_at}` |
| `search_hotels` | Hotels | 0 | `city, check_in, nights, max_price?, type?` | `list[Hotel]` (max 5) |
| `hold_room` | Hotels | 1 | `hotel_id, nights, idempotency_key` | `Hold` |
| `list_attractions` | Itinerary | 0 | `city, interests?` | `list[Attraction]` |
| `get_weather` | Itinerary | 0 | `city, date` | `Weather` (fake, deterministic) |
| `confirm_booking` | Booking | 2 | `hold_ids[], total, idempotency_key` | `Booking{ref, status}` |

## Error contract (returned to the model, never raised to the user)
```json
{"error": "validation_error", "tool": "search_flights", "details": [{"field": "date", "msg": "must be YYYY-MM-DD"}], "retryable": true}
```

## Delegation contract
`Brief{task, constraints{budget, dates, preferences}, expected_output}` → `AgentResult{status, items, cost, notes}`
