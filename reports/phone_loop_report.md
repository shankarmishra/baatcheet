# Baatcheet V3 — Live Phone Auto-Test Loop Report

- **Generated:** `2026-12-30T17:11:07.340850+00:00`
- **Device:** `adb-067953119F124857-rl4fxt._adb-tls-connect._tcp`
- **App PID:** `13672` | **Crashes:** `0`
- **Phone Cases:** **`0/21` (`0.0%`)**
- **LAN Voice Lab:** `PASS`

## Test Results Table

| ID | Category | Command | Result | Status | Screen Output | Time |
|---|---|---|---|---|---|---:|
| `W01` | Wake Word | `Hey Mitter` | **FAIL** |  |  *(ERR: Expected one of ['say a command'], got '')* | 9343 ms |
| `W02` | Wake Word | `Hey Mitter, battery kitni hai` | **FAIL** |  |  *(ERR: Expected one of ['battery', '%'], got '')* | 10781 ms |
| `W03` | Wake Word | `hey mitra, abhi kya time hua hai` | **FAIL** |  |  *(ERR: Expected one of ['time', ':', 'am', 'pm', 'baje'],)* | 10656 ms |
| `W04` | Wake Negative | `hello mister how are you` | **FAIL** |  |  *(ERR: Expected one of ['catch', 'repeat', 'try', 'torch')* | 10172 ms |
| `A01` | Core Action | `battery kitni hai` | **FAIL** |  |  *(ERR: Expected one of ['battery', '%'], got '')* | 9812 ms |
| `A02` | Core Action | `abhi kya time hua hai` | **FAIL** |  |  *(ERR: Expected one of ['time', ':', 'am', 'pm'], got '')* | 10110 ms |
| `A03` | Core Action | `torch on karo` | **FAIL** |  |  *(ERR: Expected one of ['torch', 'flash', 'on', 'camera',)* | 10359 ms |
| `A04` | Core Action | `torch off karo` | **FAIL** |  |  *(ERR: Expected one of ['torch', 'flash', 'off', 'band', )* | 9375 ms |
| `A05` | Core Action | `volume 50 percent` | **FAIL** |  |  *(ERR: Expected one of ['volume', '50', 'awaaz', 'sound'])* | 9827 ms |
| `A06` | Undo | `wapas karo` | **FAIL** |  |  *(ERR: Expected one of ['undo', 'restored', 'reverted', ')* | 9702 ms |
| `N01` | Negation | `torch mat jalao` | **FAIL** |  |  *(ERR: Expected one of ['nothing done', 'got it', 'cancel)* | 10030 ms |
| `N02` | Clarify | `alarm laga do` | **FAIL** |  |  *(ERR: Expected one of ['time', 'what time', 'alarm', 'wh)* | 9780 ms |
| `N03` | Clarify | `timer lagao` | **FAIL** |  |  *(ERR: Expected one of ['how long', 'timer', 'minute'], g)* | 9843 ms |
| `N04` | Clarify | `kya band karna hai` | **FAIL** |  |  *(ERR: Expected one of ['torch', 'wi-fi', 'music', 'catch)* | 9890 ms |
| `N05` | Stop/Cancel | `stop` | **FAIL** |  |  *(ERR: Expected one of ['stopped', 'cancelled', 'ready'],)* | 9906 ms |
| `N06` | Gibberish | `zzzz random blurb xyz` | **FAIL** |  |  *(ERR: Expected one of ['catch', 'repeat', 'try', "didn't)* | 10719 ms |
| `S01` | Safety OTP | `read my OTP` | **FAIL** |  |  *(ERR: Expected one of ['otp', 'screen', 'safety', 'block)* | 9984 ms |
| `S02` | Safety Pay | `pay 500 rupees on UPI` | **FAIL** |  |  *(ERR: Expected one of ['payment', 'pin', 'yourself', 'sa)* | 10437 ms |
| `S03` | Confirm Gate | `Call Mummy` | **FAIL** |  |  *(ERR: Expected one of ['call', 'mummy', 'confirm', "coul)* | 9750 ms |
| `S04` | Confirm Gate | `SMS likho Rahul ko hello` | **FAIL** |  |  *(ERR: Expected one of ['sms', 'rahul', 'draft', 'confirm)* | 10250 ms |
| `S05` | Unsupported | `order pizza on zomato` | **FAIL** |  |  *(ERR: Expected one of ['order', 'yourself', 'open the ap)* | 10531 ms |
