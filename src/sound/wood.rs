//! The studio's sounds: wood, not chiptune.
//!
//! A piece set down on a board is a short knock: thirty-odd resonances of the piece, the
//! board and the table under it, struck all at once and each dying away at its own rate.
//! The sounds here are exactly that — modal synthesis — with every resonance's pitch,
//! decay, level and phase measured on recordings of real wooden pieces (a matrix-pencil
//! fit: 32 modes below 1.9 kHz, 16 above), and what those leave unexplained measured too,
//! octave by octave, and played back as a hiss. Nothing recorded is shipped: the knocks
//! are rebuilt at start-up from those numbers.
//!
//! Each piece sounds like itself: the same knock, lower and longer for the heavy ones,
//! brighter and lighter for a pawn. And each sound comes in four takes, played in turn,
//! each struck a little differently, so that a run of moves never sounds like a machine.

use super::audio::Sfx;
use super::synth::RATE;

/// One resonance: its pitch in hertz, how long it takes to fall by e, its level and its
/// phase at the moment of contact.
#[derive(Clone, Copy)]
struct Mode {
    hz: f32,
    decay: f32,
    gain: f32,
    phase: f32,
}

const fn mode(hz: f32, decay: f32, gain: f32, phase: f32) -> Mode {
    Mode { hz, decay, gain, phase }
}

/// What the resonances leave unexplained, in one octave: a hiss around `hz`, its level
/// (root mean square, on the modes' scale) at the contact, falling by e in `decay`. It is
/// most of what lies above 2 kHz — the many small, close resonances and the rub of the
/// contact that make the knock sound like wood rather than like a bell.
#[derive(Clone, Copy)]
struct Hiss {
    hz: f32,
    decay: f32,
    rms: f32,
}

const fn hiss(hz: f32, decay: f32, rms: f32) -> Hiss {
    Hiss { hz, decay, rms }
}

/// One knock: its resonances and its hiss.
struct Knock {
    modes: &'static [Mode],
    hiss: [Hiss; 3],
}

/// A piece set down, four times over: four takes of the same gesture, played in turn.
const SET_A: Knock = Knock {
    modes: &[
        mode(172.0, 0.0139, 0.010, 2.98),
        mode(269.0, 0.0169, 0.010, 3.66),
        mode(405.0, 0.0155, 0.013, 0.58),
        mode(475.0, 0.0039, 0.674, 1.42),
        mode(481.0, 0.1029, 0.009, 4.79),
        mode(490.0, 0.0042, 0.727, 3.99),
        mode(545.0, 0.0219, 0.052, 5.00),
        mode(614.0, 0.0608, 0.052, 4.42),
        mode(645.0, 0.1098, 0.012, 0.49),
        mode(686.0, 0.0473, 0.016, 2.27),
        mode(727.0, 0.0407, 0.037, 5.19),
        mode(749.0, 0.0047, 0.447, 5.47),
        mode(786.0, 0.0681, 0.006, 3.27),
        mode(851.0, 0.0183, 0.024, 3.54),
        mode(886.0, 0.0335, 0.016, 2.67),
        mode(941.0, 0.0022, 1.000, 1.41),
        mode(943.0, 0.0077, 0.216, 3.66),
        mode(984.0, 0.0515, 0.011, 5.94),
        mode(1035.0, 0.0221, 0.019, 4.01),
        mode(1072.0, 0.0041, 0.419, 3.97),
        mode(1116.0, 0.0035, 0.201, 5.50),
        mode(1164.0, 0.0110, 0.046, 6.23),
        mode(1226.0, 0.0119, 0.026, 4.59),
        mode(1286.0, 0.0205, 0.017, 5.11),
        mode(1305.0, 0.0057, 0.126, 5.62),
        mode(1362.0, 0.0694, 0.002, 2.78),
        mode(1390.0, 0.0589, 0.005, 3.67),
        mode(1466.0, 0.0278, 0.007, 5.45),
        mode(1530.0, 0.0093, 0.041, 4.80),
        mode(1694.0, 0.0065, 0.011, 3.00),
        mode(1811.0, 0.0069, 0.031, 5.10),
        mode(1870.0, 0.0033, 0.075, 6.25),
        mode(1917.0, 0.0092, 0.016, 5.56),
        mode(2048.0, 0.0090, 0.010, 0.33),
        mode(2107.0, 0.0163, 0.012, 0.68),
        mode(2246.0, 0.0286, 0.005, 0.24),
        mode(2357.0, 0.0028, 0.102, 2.36),
        mode(2409.0, 0.0055, 0.058, 3.41),
        mode(2457.0, 0.0041, 0.094, 4.32),
        mode(2575.0, 0.0100, 0.012, 4.39),
        mode(2639.0, 0.0082, 0.014, 4.83),
        mode(2761.0, 0.0018, 0.114, 5.44),
        mode(3332.0, 0.0106, 0.007, 3.99),
        mode(3497.0, 0.0039, 0.038, 3.96),
        mode(3515.0, 0.0111, 0.013, 0.14),
        mode(3727.0, 0.0001, 0.239, 1.37),
        mode(3839.0, 0.0043, 0.011, 3.67),
        mode(4392.0, 0.0021, 0.023, 4.36),
    ],
    hiss: [hiss(1980.0, 0.0329, 0.008), hiss(3960.0, 0.0220, 0.009), hiss(7920.0, 0.0177, 0.003)],
};
const SET_B: Knock = Knock {
    modes: &[
        mode(149.0, 0.0115, 0.044, 4.49),
        mode(236.0, 0.0088, 0.045, 4.87),
        mode(269.0, 0.0130, 0.093, 3.56),
        mode(427.0, 0.0123, 0.102, 3.57),
        mode(472.0, 0.1255, 0.021, 0.28),
        mode(497.0, 0.0104, 0.147, 2.48),
        mode(545.0, 0.0410, 0.127, 4.65),
        mode(588.0, 0.0070, 0.738, 0.30),
        mode(617.0, 0.0561, 0.187, 2.86),
        mode(657.0, 0.0771, 0.025, 2.37),
        mode(691.0, 0.0123, 0.674, 0.58),
        mode(729.0, 0.0338, 0.138, 4.54),
        mode(770.0, 0.0384, 0.025, 1.27),
        mode(817.0, 0.2000, 0.009, 6.25),
        mode(865.0, 0.0370, 0.030, 4.95),
        mode(905.0, 0.0069, 0.332, 0.02),
        mode(955.0, 0.0108, 0.313, 0.34),
        mode(993.0, 0.2000, 0.013, 1.35),
        mode(1032.0, 0.0252, 0.024, 2.28),
        mode(1089.0, 0.0570, 0.047, 1.30),
        mode(1094.0, 0.0038, 1.000, 2.60),
        mode(1144.0, 0.0217, 0.076, 1.52),
        mode(1198.0, 0.0130, 0.052, 5.02),
        mode(1241.0, 0.0048, 0.584, 3.45),
        mode(1354.0, 0.0056, 0.166, 0.26),
        mode(1372.0, 0.0296, 0.025, 5.05),
        mode(1493.0, 0.0049, 0.208, 2.76),
        mode(1606.0, 0.0074, 0.106, 5.08),
        mode(1665.0, 0.0256, 0.028, 1.15),
        mode(1770.0, 0.0154, 0.056, 4.53),
        mode(1793.0, 0.0165, 0.035, 0.05),
        mode(1892.0, 0.0076, 0.146, 3.78),
        mode(1904.0, 0.0370, 0.024, 3.40),
        mode(1929.0, 0.0352, 0.021, 1.19),
        mode(1990.0, 0.0098, 0.049, 0.83),
        mode(2021.0, 0.0098, 0.029, 4.26),
        mode(2118.0, 0.0068, 0.142, 1.60),
        mode(2146.0, 0.0071, 0.136, 3.75),
        mode(2168.0, 0.0066, 0.033, 5.43),
        mode(2209.0, 0.0070, 0.043, 5.29),
        mode(2276.0, 0.0077, 0.057, 5.28),
        mode(2334.0, 0.0136, 0.019, 5.56),
        mode(2382.0, 0.0070, 0.059, 6.06),
        mode(2442.0, 0.0056, 0.126, 1.63),
        mode(2490.0, 0.0131, 0.030, 3.73),
        mode(2581.0, 0.0118, 0.019, 2.69),
        mode(3676.0, 0.0002, 0.255, 4.93),
        mode(4172.0, 0.0005, 0.135, 1.86),
    ],
    hiss: [hiss(1980.0, 0.0258, 0.031), hiss(3960.0, 0.0145, 0.018), hiss(7920.0, 0.0162, 0.004)],
};
const SET_C: Knock = Knock {
    modes: &[
        mode(117.0, 0.0112, 0.024, 3.46),
        mode(237.0, 0.0125, 0.033, 2.00),
        mode(311.0, 0.0151, 0.061, 2.11),
        mode(339.0, 0.0178, 0.023, std::f32::consts::PI),
        mode(396.0, 0.0337, 0.016, 0.07),
        mode(450.0, 0.0066, 0.263, 1.55),
        mode(473.0, 0.0127, 0.155, 2.65),
        mode(527.0, 0.0123, 0.040, 0.86),
        mode(547.0, 0.0155, 0.172, 2.38),
        mode(599.0, 0.0158, 0.341, 2.91),
        mode(625.0, 0.0883, 0.072, 4.21),
        mode(671.0, 0.0221, 0.043, 3.89),
        mode(689.0, 0.0060, 1.000, 5.23),
        mode(737.0, 0.0106, 0.258, 5.11),
        mode(856.0, 0.0366, 0.067, 4.49),
        mode(882.0, 0.0124, 0.269, 3.33),
        mode(908.0, 0.0116, 0.245, 3.04),
        mode(960.0, 0.0099, 0.219, 0.75),
        mode(989.0, 0.0587, 0.023, 4.21),
        mode(1025.0, 0.0578, 0.023, 1.86),
        mode(1111.0, 0.0071, 0.278, 0.79),
        mode(1174.0, 0.0040, 0.705, 5.93),
        mode(1301.0, 0.0086, 0.172, 1.69),
        mode(1386.0, 0.0228, 0.034, 1.63),
        mode(1409.0, 0.0059, 0.141, 2.05),
        mode(1483.0, 0.0118, 0.072, 2.66),
        mode(1505.0, 0.0154, 0.036, 3.36),
        mode(1584.0, 0.0165, 0.022, 5.37),
        mode(1666.0, 0.0089, 0.058, 2.07),
        mode(1732.0, 0.0139, 0.033, 1.33),
        mode(1779.0, 0.0063, 0.081, 3.28),
        mode(1837.0, 0.0113, 0.026, 0.02),
        mode(2011.0, 0.0088, 0.025, 5.75),
        mode(2099.0, 0.0085, 0.016, 1.25),
        mode(2135.0, 0.0099, 0.021, 0.46),
        mode(2425.0, 0.0074, 0.017, 2.01),
        mode(2474.0, 0.0161, 0.009, 5.51),
        mode(2529.0, 0.0041, 0.076, 2.03),
        mode(2791.0, 0.0102, 0.011, 1.85),
        mode(2883.0, 0.0014, 0.098, 4.19),
        mode(3187.0, 0.0048, 0.026, 1.39),
        mode(3305.0, 0.0040, 0.024, 4.36),
        mode(3524.0, 0.0075, 0.012, 4.39),
        mode(3650.0, 0.0032, 0.019, 4.35),
        mode(3812.0, 0.0032, 0.022, 5.42),
        mode(4913.0, 0.0010, 0.055, 0.06),
        mode(5241.0, 0.0013, 0.056, 1.97),
        mode(5606.0, 0.0019, 0.023, 3.83),
    ],
    hiss: [hiss(1980.0, 0.0800, 0.009), hiss(3960.0, 0.0175, 0.008), hiss(7920.0, 0.0182, 0.003)],
};
const SET_D: Knock = Knock {
    modes: &[
        mode(273.0, 0.0077, 0.036, 6.05),
        mode(310.0, 0.0167, 0.028, 3.70),
        mode(414.0, 0.0113, 0.071, 4.88),
        mode(477.0, 0.0920, 0.020, 4.12),
        mode(485.0, 0.0055, 0.181, 2.44),
        mode(545.0, 0.0486, 0.042, 3.49),
        mode(595.0, 0.0196, 0.167, 4.76),
        mode(623.0, 0.1138, 0.033, 5.71),
        mode(670.0, 0.0055, 1.000, 0.73),
        mode(674.0, 0.0203, 0.152, 2.63),
        mode(751.0, 0.0053, 0.580, 2.70),
        mode(759.0, 0.0311, 0.025, 3.80),
        mode(862.0, 0.0158, 0.257, 5.63),
        mode(891.0, 0.0069, 0.525, 5.13),
        mode(957.0, 0.0165, 0.251, 5.90),
        mode(989.0, 0.0142, 0.156, 4.94),
        mode(1027.0, 0.0480, 0.048, 5.82),
        mode(1109.0, 0.0088, 0.439, 3.39),
        mode(1150.0, 0.0142, 0.107, 2.45),
        mode(1193.0, 0.0161, 0.035, 1.20),
        mode(1251.0, 0.0076, 0.138, 2.01),
        mode(1276.0, 0.0178, 0.037, 1.94),
        mode(1367.0, 0.0565, 0.011, 1.50),
        mode(1424.0, 0.0043, 0.557, 1.22),
        mode(1434.0, 0.0216, 0.034, 4.27),
        mode(1470.0, 0.0498, 0.022, 4.67),
        mode(1516.0, 0.0572, 0.012, 4.32),
        mode(1683.0, 0.0230, 0.016, 3.10),
        mode(1724.0, 0.0051, 0.152, 1.36),
        mode(1767.0, 0.0195, 0.017, 2.85),
        mode(1843.0, 0.0057, 0.118, 2.93),
        mode(1877.0, 0.0056, 0.226, 4.48),
        mode(1904.0, 0.0184, 0.022, 4.77),
        mode(1944.0, 0.0228, 0.015, 3.93),
        mode(1986.0, 0.0246, 0.012, 5.36),
        mode(2033.0, 0.0071, 0.025, 3.00),
        mode(2118.0, 0.0035, 0.153, 2.45),
        mode(2168.0, 0.0142, 0.021, 2.19),
        mode(2452.0, 0.0081, 0.025, 4.17),
        mode(2533.0, 0.0078, 0.022, 2.75),
        mode(2639.0, 0.0059, 0.029, 3.51),
        mode(2759.0, 0.0026, 0.102, 4.86),
        mode(2814.0, 0.0001, 0.424, 0.85),
        mode(3019.0, 0.0028, 0.032, 5.79),
        mode(4095.0, 0.0018, 0.058, 3.33),
        mode(5019.0, 0.0010, 0.084, 3.30),
        mode(5685.0, 0.0009, 0.084, 4.40),
        mode(6356.0, 0.0015, 0.042, 5.61),
    ],
    hiss: [hiss(1980.0, 0.0355, 0.020), hiss(3960.0, 0.0165, 0.010), hiss(7920.0, 0.0044, 0.010)],
};
/// A capture, first knock: the taking piece set down hard on the taken one's square.
const TAKE_HIT: Knock = Knock {
    modes: &[
        mode(82.0, 0.0178, 0.033, 0.56),
        mode(150.0, 0.0226, 0.019, 5.03),
        mode(203.0, 0.0077, 0.037, 0.24),
        mode(316.0, 0.0024, 0.340, 1.07),
        mode(337.0, 0.0085, 0.068, 3.69),
        mode(433.0, 0.0109, 0.115, 0.95),
        mode(477.0, 0.0050, 1.000, 2.39),
        mode(487.0, 0.0077, 0.487, 5.13),
        mode(538.0, 0.0242, 0.108, 4.81),
        mode(593.0, 0.0247, 0.214, 4.43),
        mode(629.0, 0.1236, 0.062, 3.95),
        mode(660.0, 0.0139, 0.348, 5.76),
        mode(697.0, 0.0124, 0.622, 5.32),
        mode(740.0, 0.0086, 0.467, 0.56),
        mode(789.0, 0.0075, 0.360, 1.22),
        mode(851.0, 0.0080, 0.797, 1.02),
        mode(871.0, 0.0086, 0.945, 2.99),
        mode(915.0, 0.0195, 0.199, 3.34),
        mode(964.0, 0.0169, 0.261, 2.66),
        mode(992.0, 0.0088, 0.361, 4.21),
        mode(1031.0, 0.0371, 0.048, 5.43),
        mode(1080.0, 0.0259, 0.088, 5.15),
        mode(1129.0, 0.0196, 0.096, 4.71),
        mode(1180.0, 0.0109, 0.097, 4.91),
        mode(1234.0, 0.0285, 0.058, 5.56),
        mode(1283.0, 0.0262, 0.069, 5.24),
        mode(1321.0, 0.0161, 0.054, 0.37),
        mode(1611.0, 0.0246, 0.018, 1.37),
        mode(1670.0, 0.0220, 0.031, 1.08),
        mode(1707.0, 0.0161, 0.052, 2.79),
        mode(1739.0, 0.0137, 0.049, 4.71),
        mode(1819.0, 0.0037, 0.086, 5.54),
        mode(1924.0, 0.0286, 0.010, 3.39),
        mode(1990.0, 0.0085, 0.024, 3.82),
        mode(2179.0, 0.0186, 0.017, 5.42),
        mode(2224.0, 0.0136, 0.019, 5.72),
        mode(2500.0, 0.0086, 0.020, 1.05),
        mode(2604.0, 0.0369, 0.010, 0.46),
        mode(2644.0, 0.0275, 0.013, 1.49),
        mode(3339.0, 0.0199, 0.020, 5.45),
        mode(3390.0, 0.0124, 0.057, 5.80),
        mode(3404.0, 0.0019, 0.068, 3.34),
        mode(3427.0, 0.0138, 0.065, 0.61),
        mode(3471.0, 0.0148, 0.044, 1.42),
        mode(3529.0, 0.0128, 0.031, 1.33),
        mode(3585.0, 0.0195, 0.022, 1.73),
        mode(3628.0, 0.0197, 0.026, 2.65),
        mode(4685.0, 0.0029, 0.053, 2.08),
    ],
    hiss: [hiss(1980.0, 0.0364, 0.025), hiss(3960.0, 0.0536, 0.016), hiss(7920.0, 0.0317, 0.014)],
};
/// A capture, second knock: the taken piece put down beside the board.
const TAKE_ASIDE: Knock = Knock {
    modes: &[
        mode(152.0, 0.0736, 0.017, 4.99),
        mode(169.0, 0.1020, 0.021, 1.15),
        mode(371.0, 0.0512, 0.016, 3.90),
        mode(413.0, 0.0074, 0.045, 2.68),
        mode(445.0, 0.0229, 0.054, 5.42),
        mode(492.0, 0.0091, 0.142, 4.35),
        mode(523.0, 0.0096, 0.147, 5.54),
        mode(571.0, 0.0111, 0.293, 5.29),
        mode(611.0, 0.0481, 0.084, 0.15),
        mode(618.0, 0.0005, 1.000, 2.95),
        mode(656.0, 0.0091, 0.400, 5.62),
        mode(695.0, 0.0132, 0.219, 4.22),
        mode(710.0, 0.0068, 0.567, 1.17),
        mode(777.0, 0.0351, 0.025, 1.74),
        mode(822.0, 0.0022, 0.036, 5.13),
        mode(865.0, 0.0311, 0.159, 6.09),
        mode(890.0, 0.0195, 0.213, 0.85),
        mode(942.0, 0.0336, 0.158, 5.98),
        mode(983.0, 0.0122, 0.074, 4.92),
        mode(1013.0, 0.0326, 0.097, 0.78),
        mode(1080.0, 0.0066, 0.198, 1.12),
        mode(1087.0, 0.0214, 0.142, 2.40),
        mode(1137.0, 0.0474, 0.043, 1.33),
        mode(1174.0, 0.0151, 0.034, 2.14),
        mode(1230.0, 0.1839, 0.022, 6.27),
        mode(1290.0, 0.0620, 0.028, 2.50),
        mode(1312.0, 0.0131, 0.033, 3.22),
        mode(1520.0, 0.0097, 0.065, 0.50),
        mode(1553.0, 0.0004, 0.769, 3.23),
        mode(1587.0, 0.0203, 0.018, 5.22),
        mode(1797.0, 0.0173, 0.018, 0.99),
        mode(2065.0, 0.0088, 0.082, 5.24),
        mode(2323.0, 0.0106, 0.076, 4.08),
        mode(2434.0, 0.0086, 0.112, 4.28),
        mode(2613.0, 0.0049, 0.194, 1.06),
        mode(2881.0, 0.0046, 0.292, 1.19),
        mode(2955.0, 0.0022, 0.266, 3.21),
        mode(3043.0, 0.0072, 0.102, 5.65),
        mode(3296.0, 0.0137, 0.081, 4.20),
        mode(3408.0, 0.0185, 0.088, 3.91),
        mode(3415.0, 0.0113, 0.261, 5.92),
        mode(3517.0, 0.0074, 0.143, 0.55),
        mode(3580.0, 0.0084, 0.161, 2.94),
        mode(3591.0, 0.0109, 0.127, 3.80),
        mode(3639.0, 0.0095, 0.083, 0.74),
        mode(3987.0, 0.0100, 0.106, 0.17),
        mode(4144.0, 0.0062, 0.099, 3.09),
    ],
    hiss: [hiss(1980.0, 0.0586, 0.037), hiss(3960.0, 0.0351, 0.060), hiss(7920.0, 0.0167, 0.060)],
};

const SET: [&Knock; 4] = [&SET_A, &SET_B, &SET_C, &SET_D];

/// Takes of each sound; the variants the player is asked for are the six pieces' takes,
/// one after the other.
pub const TAKES: u32 = 4;
/// Variants to render: every piece's takes.
pub const VARIANTS: u32 = 6 * TAKES;

/// How a knock is changed for a piece.
#[derive(Clone, Copy)]
struct Body {
    /// Every resonance shifted by this: a bigger piece rings lower.
    pitch: f32,
    /// Every decay stretched by this: a heavier piece rings longer.
    decay: f32,
    /// Tilt of the spectrum, in level per octave above 1 kHz: a light piece clicks.
    bright: f32,
    /// The knock's loudness.
    level: f32,
}

/// Pawn, knight, bishop, rook, queen, king.
const BODIES: [Body; 6] = [
    Body { pitch: 1.07, decay: 0.85, bright: 0.18, level: 0.82 },
    Body { pitch: 1.00, decay: 1.00, bright: 0.0, level: 0.92 },
    Body { pitch: 1.03, decay: 0.95, bright: 0.08, level: 0.90 },
    Body { pitch: 0.95, decay: 1.10, bright: -0.05, level: 0.96 },
    Body { pitch: 0.93, decay: 1.15, bright: -0.08, level: 1.0 },
    Body { pitch: 0.90, decay: 1.22, bright: -0.12, level: 1.0 },
];
const NEUTRAL: Body = Body { pitch: 1.0, decay: 1.0, bright: 0.0, level: 1.0 };

/// The hiss as measured, against the residue of a fit that started at the contact, comes
/// out too loud once added to resonances that ring from the very first sample: this
/// brings the share of the spectrum above 2 kHz back to the recordings'.
const HISS_LEVEL: f32 = 0.25;

/// The longest any resonance is let ring, in seconds.
const LONGEST: f32 = 0.2;

/// A number in [-1, 1) from a seed.
fn noise(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

/// One knock, changed for `body`, loudness `weight`, added into `out` from sample `at`.
fn knock(out: &mut [f32], at: usize, k: &Knock, body: Body, weight: f32, seed: &mut u64) {
    ring(out, at, k.modes, body, weight, seed);
    for h in &k.hiss {
        rustle(out, at, *h, body, weight, seed);
    }
}

/// The level a body gives a sound at `hz`.
fn tilt(body: Body, hz: f32) -> f32 {
    let octaves = (hz / 1000.0).log2().max(0.0);
    (1.0 + body.bright * octaves).max(0.1)
}

/// One octave of hiss: white noise through a band-pass filter (a biquad, an octave wide),
/// brought to the level asked for and dying away.
fn rustle(out: &mut [f32], at: usize, h: Hiss, body: Body, weight: f32, seed: &mut u64) {
    let rate = RATE as f32;
    let hz = h.hz * body.pitch;
    if hz >= rate * 0.45 {
        return;
    }
    let w = std::f32::consts::TAU * hz / rate;
    let alpha = w.sin() / (2.0 * std::f32::consts::SQRT_2);
    let a0 = 1.0 + alpha;
    let (b0, a1, a2) = (alpha / a0, -2.0 * w.cos() / a0, (1.0 - alpha) / a0);
    let filter = |seed: &mut u64, n: usize, mut sink: Box<dyn FnMut(usize, f32) + '_>| {
        let (mut x1, mut x2, mut y1, mut y2) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for i in 0..n {
            let x = noise(seed);
            let y = b0 * x - b0 * x2 - a1 * y1 - a2 * y2;
            (x2, x1, y2, y1) = (x1, x, y1, y);
            sink(i, y);
        }
    };
    // The filtered noise's own level, measured once, to scale it to the one asked for.
    let mut power = 0.0f32;
    let probe = 4096;
    let mut probe_seed = *seed ^ 0x51ce;
    filter(&mut probe_seed, probe, Box::new(|_, y| power += y * y));
    let scale = HISS_LEVEL * h.rms * weight * tilt(body, hz) * (1.0 + 0.1 * noise(seed)) / (power / probe as f32).sqrt().max(1e-6);
    let decay = h.decay * body.decay;
    let length = (decay * 7.0 * rate) as usize;
    let rise = (0.0002 * rate) as usize;
    let fall = (-1.0 / (decay * rate)).exp();
    let mut env = 1.0f32;
    filter(seed, length, Box::new(|i, y| {
        if let Some(sample) = out.get_mut(at + i) {
            let ramp = if i < rise { i as f32 / rise as f32 } else { 1.0 };
            *sample += ramp * env * scale * y;
        }
        env *= fall;
    }));
}

/// The resonances of a knock.
fn ring(out: &mut [f32], at: usize, modes: &[Mode], body: Body, weight: f32, seed: &mut u64) {
    let rate = RATE as f32;
    debug_assert!(body.pitch > 0.5 && body.pitch < 2.0 && body.decay > 0.0);
    for m in modes {
        // Each strike a little different: under a percent of pitch, a few of level.
        let hz = m.hz * body.pitch * (1.0 + 0.006 * noise(seed));
        if hz >= rate * 0.45 {
            continue;
        }
        let decay = (m.decay * body.decay).min(LONGEST);
        let gain = m.gain * weight * (1.0 + 0.08 * noise(seed)) * tilt(body, hz);
        // A damped sinusoid, as a rotating phasor: one complex product a sample.
        let (r, w) = ((-1.0 / (decay * rate)).exp(), std::f32::consts::TAU * hz / rate);
        let (step_re, step_im) = (r * w.cos(), r * w.sin());
        let phase = m.phase + 0.15 * noise(seed);
        let (mut re, mut im) = (gain * phase.cos(), gain * phase.sin());
        let length = (decay * 7.0 * rate) as usize;
        // A fifth of a millisecond of rise: the contact, without a click.
        let rise = (0.0002 * rate) as usize;
        for i in 0..length {
            let Some(sample) = out.get_mut(at + i) else { break };
            let ramp = if i < rise { i as f32 / rise as f32 } else { 1.0 };
            *sample += ramp * re;
            (re, im) = (re * step_re - im * step_im, re * step_im + im * step_re);
        }
    }
}

/// A clip of that length, silent.
fn silence(seconds: f32) -> Vec<f32> {
    vec![0.0; (seconds * RATE as f32) as usize]
}

/// Brings the loudest sample to `peak`.
fn normalise(mut clip: Vec<f32>, peak: f32) -> Vec<f32> {
    let top = clip.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    if top > 0.0 {
        for s in &mut clip {
            *s *= peak / top;
        }
    }
    clip
}

/// A soft, low wooden note, as a marimba bar struck gently: the fundamental, its
/// overtones at four and ten times, the last two short.
fn bar(out: &mut [f32], at: usize, hz: f32, weight: f32, seed: &mut u64) {
    let modes = [mode(hz, 0.55, 1.0, 0.0), mode(hz * 3.93, 0.16, 0.30, 0.0), mode(hz * 9.9, 0.05, 0.10, 0.0)];
    ring(out, at, &modes, NEUTRAL, weight, seed);
}

/// The studio's sound for `sfx`, variant `variant`: take `variant % TAKES` of the piece
/// `variant / TAKES` (pawn, knight, bishop, rook, queen, king), for the sounds a piece
/// makes. Only the sounds the studio plays have one of their own; the others fall back to
/// a plain knock.
pub fn clip(sfx: Sfx, variant: u32) -> Vec<f32> {
    let take = (variant % TAKES) as usize;
    let body = BODIES[(variant / TAKES) as usize % BODIES.len()];
    let mut seed = 0x5eed_0000_u64 + u64::from(variant) * 0x9e37_79b9 + sfx as u64 * 0x1000_0001;
    let rate = RATE as f32;
    match sfx {
        // A move: one knock.
        Sfx::Land => {
            let mut c = silence(0.45);
            knock(&mut c, 0, SET[take], body, 1.0, &mut seed);
            normalise(c, 0.75 * body.level)
        }
        // A capture: the taking piece set down, then the taken one put aside, nearly as
        // loud, some seventy milliseconds later.
        Sfx::Capture => {
            let mut c = silence(0.55);
            let first: &Knock = if take.is_multiple_of(2) { &TAKE_HIT } else { SET[take] };
            knock(&mut c, 0, first, body, 1.0, &mut seed);
            let later = ((0.064 + 0.006 * take as f32) * rate) as usize;
            let aside = Body { pitch: 1.0 + 0.02 * noise(&mut seed), ..NEUTRAL };
            knock(&mut c, later, &TAKE_ASIDE, aside, 0.75, &mut seed);
            normalise(c, 0.85 * body.level)
        }
        // Check: a faint, light tick after the move's knock — heard, not insisted on.
        Sfx::JingleCheck => {
            let mut c = silence(0.3);
            knock(&mut c, (0.06 * rate) as usize, SET[take], BODIES[0], 1.0, &mut seed);
            normalise(c, 0.22)
        }
        // The end: two soft bars falling a fifth.
        Sfx::JingleMate => {
            let mut c = silence(2.0);
            bar(&mut c, 0, 330.0, 0.8, &mut seed);
            bar(&mut c, (0.28 * rate) as usize, 220.0, 1.0, &mut seed);
            normalise(c, 0.5)
        }
        _ => {
            let mut c = silence(0.45);
            knock(&mut c, 0, SET[take], BODIES[0], 1.0, &mut seed);
            normalise(c, 0.5)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_sound_is_short_loud_enough_and_never_clips() {
        for sfx in Sfx::EVERY {
            for v in 0..VARIANTS {
                let c = clip(sfx, v);
                assert!(!c.is_empty() && c.len() <= 2 * RATE as usize, "{sfx:?}");
                let peak = c.iter().fold(0.0f32, |m, s| m.max(s.abs()));
                assert!(peak > 0.1 && peak <= 1.0, "{sfx:?}: {peak}");
                assert!(c.iter().all(|s| s.is_finite()));
            }
        }
    }

    #[test]
    fn the_takes_differ_and_so_do_the_pieces() {
        assert_ne!(clip(Sfx::Land, 0), clip(Sfx::Land, 1));
        assert_ne!(clip(Sfx::Land, 0), clip(Sfx::Land, 5 * TAKES));
    }

    /// The spectral centre of a clip, in hertz.
    fn centroid(c: &[f32]) -> f32 {
        // A plain DFT over the first 40 ms, every 25 Hz up to 6 kHz: enough for a test.
        let n = (0.04 * RATE as f32) as usize;
        let (mut weighted, mut total) = (0.0f32, 0.0f32);
        for k in 1..240 {
            let hz = 25.0 * k as f32;
            let (mut re, mut im) = (0.0f32, 0.0f32);
            for (i, s) in c.iter().take(n).enumerate() {
                let a = std::f32::consts::TAU * hz * i as f32 / RATE as f32;
                re += s * a.cos();
                im += s * a.sin();
            }
            let mag = (re * re + im * im).sqrt();
            weighted += hz * mag;
            total += mag;
        }
        weighted / total
    }

    #[test]
    fn a_king_sounds_lower_than_a_pawn() {
        let pawn = centroid(&clip(Sfx::Land, 0));
        let king = centroid(&clip(Sfx::Land, 5 * TAKES));
        assert!(king < pawn * 0.95, "{king} {pawn}");
    }
}
