// Copyright (c) 2026 Steven Michael
// SPDX-License-Identifier: MIT

//! WebAssembly entry points for the interactive documentation.

#![deny(unsafe_code)]
// Native builds exercise the models through tests. Browser exports exist only on Wasm.
#![cfg_attr(not(any(target_arch = "wasm32", test)), allow(dead_code))]

mod attitude;
mod fft;
mod image;
mod kalman;
mod lorenz;
mod optim;
mod pendulum;
