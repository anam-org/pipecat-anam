# Changelog

All notable changes to pipecat-anam will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!-- version list -->

## v0.3.0 (2026-12-21)


## v0.3.0-alpha.1 (2026-12-10)

### Features

- **transport**: Drive the avatar over Daily app messages
  ([#35](https://github.com/anam-org/pipecat-anam/pull/35),
  [`c06a730`](https://github.com/anam-org/pipecat-anam/commit/c06a73063c0c6f413abbd6ff93f62204799c25ac))

### Breaking Changes

- **transport**: Requires Pipecat 1.18.0 or later. The ice_servers argument of AnamTransport and
  send_director_note_cue() are deprecated: both have no effect, warn when used, and will be removed
  in a future release. Director note cues now come from expressive conversation when
  director_note_cues_enabled is set.


## v0.2.1-alpha.1 (2026-12-04)

### Bug Fixes

- Keep early session-ready and skip interrupt on an ended Anam session
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

- Treat only SessionEndedError from interrupt as a normal end (ENG-4550)
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

- **deps**: Bump anam python-sdk to 0.13.0 for signalling reconnects
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

- **deps**: Bump anam python-sdk to 0.15.0 for SDP over HTTP (ENGINE-39)
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

- **deps**: Bump anam python-sdk to 0.15.0 for signalling reconnects
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

- **deps**: Pin anam python-sdk 0.13.1 (ENG-4550)
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

- **transport**: Skip interrupt on an ending Anam session (ENG-4550)
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

- **video**: Swallow SessionError from interrupt while the session is ending (ENG-4550)
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

### Code Style

- Combine nested if flagged by ruff SIM102 ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

### Continuous Integration

- Run pytest on Python 3.11 and 3.12 ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

### Documentation

- Note the reconnect and interrupt behaviour changes in the changelog
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

### Refactoring

- Gate the Anam send task on one ready condition
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

- Keep the _session_ready_event name in AnamVideoService
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

### Testing

- Assert the video ending-window interrupt stays quiet (ENG-4550)
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

- Cover a dropped signalling socket that the real SDK reconnects (ENG-4550)
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

- Drop narrating comments from the real-SDK close tests
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

- Keep the real-SDK tests that cover this change
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

- Let the loop run between session-ready and ICE connected in the early-ready test
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

- Order the remote-first video cleanup race and expect one error
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

- Push TTS through pipecat-anam after a normal remote end (ENG-4550)
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

- Run the real SDK connect in the startup ordering tests
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

- Run the transport close paths on the real anam 0.13 SDK
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

- Run the video service close paths on the real anam 0.13 SDK
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

- Tighten the real-SDK close tests after review (ENG-4550)
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))

- **transport**: Cover the is_active guard before interrupt during a local stop (ENG-4550)
  ([#33](https://github.com/anam-org/pipecat-anam/pull/33),
  [`21e5614`](https://github.com/anam-org/pipecat-anam/commit/21e5614c7231e40300fe7e762d4ff022dd692f05))


## v0.2.0-alpha.8 (2026-10-23)

### Bug Fixes

- Support Pipecat 1.13 and correctly tear down avatar on unrecoverable errors
  ([`fd680c9`](https://github.com/anam-org/pipecat-anam/commit/fd680c980ed755b725992a6c8a87e7e7a7b96d17))

### Breaking Changes

- Requires Pipecat 1.13+. Avatar failures mark the processor unusable but do not cancel the
  PipelineWorker by default (CONTINUE); use processor_unusable_policy or on_error to end the call.


## v0.2.0-alpha.7 (2026-10-02)

### Bug Fixes

- **deps**: Bump python-SDK version to 0.12.0
  ([`cc2c334`](https://github.com/anam-org/pipecat-anam/commit/cc2c33450acf5394edfa1dc3b37df55148130ea7))


## v0.2.0-alpha.6 (2026-09-04)

### Bug Fixes

- Pipecat 1.8.0 Daily transport lifecycle compatibility
  ([#30](https://github.com/anam-org/pipecat-anam/pull/30),
  [`c6d961c`](https://github.com/anam-org/pipecat-anam/commit/c6d961c1fb851bf7f70c446cdc27c32a545f9a4d))


## [Unreleased]

### Changed

- Require `anam` `0.15.0`. When the engine enables it for the session, the SDK sends its first SDP offer over HTTP instead of waiting for the signalling WebSocket, which shortens connection setup. The SDK also reconnects a dropped signalling WebSocket and the avatar session continues, so a short network drop no longer reports an error or ends the session. A signalling drop reports an error only when the reconnect attempts are used up; the close code is then `signalling_failure` (it was `signalling_closed`).
- An `interrupt()` failure in `AnamVideoService` is logged at error level and no longer produces an `ErrorFrame`. The `InterruptionFrame` is still forwarded.
- Require Pipecat `1.13.0+` and Python `3.11+`. `AnamTransport` no longer calls removed `DailyTransportClient.start()`. If you need an older Pipecat, use `pipecat-anam` `0.2.0-alpha.7` or earlier.
- Read agent-audio sample rate from `FrameProcessorSetup` instead of deprecated `StartFrame.audio_out_sample_rate`.
- `AnamTransport` and `AnamVideoService` report unrecoverable errors with `push_error(..., force_treat_as_permanent=True)` instead of the deprecated `fatal=True` (removed in Pipecat 2.0.0). Before reporting, they tear down their own transport side: `AnamTransport` closes the Anam session and leaves Daily; `AnamVideoService` closes the Anam session and stops its frame consumers. Each reports the error once. The failing processor is marked unusable; the `PipelineWorker`'s `processor_unusable_policy` (default `CONTINUE` in Pipecat 1.13) decides whether the worker keeps running, ends gracefully, or cancels.
- On avatar loss (avatar leaves Daily, Anam session closes unexpectedly, or Daily disconnects), `AnamTransport` closes the Anam session and leaves the Daily room. It does not cancel the `PipelineWorker`; with the default `CONTINUE` policy the worker keeps running, so end it from your `on_error` handler if needed.
- `AnamVideoService` now treats video/audio frame consumer failures and abnormal Anam connection closes as unrecoverable, like connect failures.
- `AnamTransport` passes the required `on_network_connection_status_updated` Daily callback and checks a successful Daily join via the `on_joined` callback instead of the removed `_joined` attribute.

## v0.2.0-alpha.5 (2026-08-07)

### Features

- Session region and region policy options ([#28](https://github.com/anam-org/pipecat-anam/pull/28),
  [`e460a13`](https://github.com/anam-org/pipecat-anam/commit/e460a138a2b7422b2ec8f75b706ad1e0e5782747))


## v0.2.0-alpha.4 (2026-08-05)

### Bug Fixes

- Treat empty env vars as unset for optional session options
  ([`52693d9`](https://github.com/anam-org/pipecat-anam/commit/52693d9b85583a0f4a5f266f3c2dc00dec1edd7d))

### Features

- Show_ai_avatar_disclosure session option
  ([`aeca44d`](https://github.com/anam-org/pipecat-anam/commit/aeca44df6cfe52d87060fe556b82e4d0d1f30b63))


## v0.2.0-alpha.3 (2026-08-04)

### Features

- Session video dimensions (portrait/landscape)
  ([`1439f62`](https://github.com/anam-org/pipecat-anam/commit/1439f624094e3752240ba14317bd73d9caed8f82))


## v0.2.0-alpha.2 (2026-07-09)

### Features

- Support for director notes
  ([`babe3ba`](https://github.com/anam-org/pipecat-anam/commit/babe3baacd1009a414e8aacce38ec04ff91bb325))


## v0.2.0-alpha.1 (2026-07-06)

### Documentation

- Default examples and docs to use cara-4
  ([`a0ae8f7`](https://github.com/anam-org/pipecat-anam/commit/a0ae8f7380d1f8c66c2386d13254358d23bb55ff))

### Features

- Deliver app messages via AnamOutputTransport.send_message
  ([`2dd749d`](https://github.com/anam-org/pipecat-anam/commit/2dd749d2e40f96adb679032c598d6cc4a08b9c46))

- **transport**: Deliver app messages via AnamOutputTransport.send_message
  ([`2dd749d`](https://github.com/anam-org/pipecat-anam/commit/2dd749d2e40f96adb679032c598d6cc4a08b9c46))

### Testing

- Construct real objects instead of bypassing __init__ via __new__
  ([`2dd749d`](https://github.com/anam-org/pipecat-anam/commit/2dd749d2e40f96adb679032c598d6cc4a08b9c46))


## v0.1.0 (2026-06-18)


## v0.1.0-alpha.3 (2026-06-18)

### Documentation

- Anam Transport Example for Pipecat Cloud.
  ([#19](https://github.com/anam-org/pipecat-anam/pull/19),
  [`8e5a159`](https://github.com/anam-org/pipecat-anam/commit/8e5a1593860f7640d24c621e3f8120f3d6fc1ee4))

### Features

- Bump Python and fix AnamTransport close ([#20](https://github.com/anam-org/pipecat-anam/pull/20),
  [`1330024`](https://github.com/anam-org/pipecat-anam/commit/1330024c498a16ba025b44024518bfaf7c4478cd))


## v0.1.0-alpha.2 (2026-06-12)

### Bug Fixes

- AnamTransport connection ([#18](https://github.com/anam-org/pipecat-anam/pull/18),
  [`1821753`](https://github.com/anam-org/pipecat-anam/commit/182175391e543c93e73d146e9094f4989f141a5a))


## v0.1.0-alpha.1 (2026-06-02)

### Features

- AnamTransport with egress to Daily room
  ([`74bca34`](https://github.com/anam-org/pipecat-anam/commit/74bca34150c071f74ea55f6123fa9727c0798797))


## v0.0.4-alpha.2 (2026-05-08)

### Bug Fixes

- Non blocking start
  ([`48c1e1f`](https://github.com/anam-org/pipecat-anam/commit/48c1e1f20f5eb65e317900c7b68aa68c49784090))


## v0.0.4-alpha.1 (2026-05-05)

### Bug Fixes

- Interrupt race condition with TTSStartedFrame
  ([#14](https://github.com/anam-org/pipecat-anam/pull/14),
  [`3b963df`](https://github.com/anam-org/pipecat-anam/commit/3b963dfa2933874e9e8cf9c8fae7408f1f88be22))


## v0.0.3 (2026-04-20)


## v0.0.3-alpha.4 (2026-04-20)

### Bug Fixes

- Pin hq video track
  ([`c69264e`](https://github.com/anam-org/pipecat-anam/commit/c69264e42c8fcd78f59d7c0369ec24b0d19d408e))

### Chores

- Bump python version ([#12](https://github.com/anam-org/pipecat-anam/pull/12),
  [`5f0951e`](https://github.com/anam-org/pipecat-anam/commit/5f0951ecee55eacb97741663be615452d6a1e24a))

### Documentation

- Example post-processing crop filter
  ([`85de8be`](https://github.com/anam-org/pipecat-anam/commit/85de8be93f1eb1d1d3fe23d9bf235cf0a38836c3))


## v0.0.3-alpha.3 (2026-03-18)

### Bug Fixes

- Serialize TTS lifecycle handling
  ([`4b1a122`](https://github.com/anam-org/pipecat-anam/commit/4b1a12279efe7eb958ebe461ccccd7d577f2a202))


## v0.0.3-alpha.2 (2026-03-11)

### Bug Fixes

- Re-use handler for existing context_id ([#6](https://github.com/anam-org/pipecat-anam/pull/6),
  [`282985c`](https://github.com/anam-org/pipecat-anam/commit/282985cb89ad0d776dfa8cba76d344aa831d7ea2))


## v0.0.3-alpha.1 (2026-03-09)

### Bug Fixes

- Tts stability
  ([`073381e`](https://github.com/anam-org/pipecat-anam/commit/073381e17f173027f350cee4d26050d973f8316c))


## v0.0.2 (2026-03-06)


## v0.0.2-alpha.1 (2026-03-02)

### Bug Fixes

- Set sample rate dynamically from startFrame
  ([#4](https://github.com/anam-org/pipecat-anam/pull/4),
  [`d2e06ac`](https://github.com/anam-org/pipecat-anam/commit/d2e06acb5ac5127a00b7c059986781bbf241fc76))


## v0.0.1 (2026-02-25)


## v0.0.0 (2026-02-25)

- Initial Release

## [Unreleased]

### Added

- Initial release with `AnamVideoService` for Pipecat
- Real-time (A/V synchronized) avatar animation from TTS audio
- Interrupt handling for natural conversations
- Session management and cleanup
