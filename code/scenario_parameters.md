# Scenario Parameter Settings for Stochastic Simulation

This document lists the parameter values used for each of the four simulated scenarios in the battery aging model.

## Parameter Definitions

*   **CPU Beta Distribution ($\alpha, \beta$)**: Determines the distribution of CPU load (0 to 1). Mean = $\alpha / (\alpha + \beta)$.
*   **Network Markov Chain ($p_{loss}, p_{recover}$)**:
    *   $p_{loss}$: Probability of switching from WiFi to Cellular in one time step (dt=1s).
    *   $p_{recover}$: Probability of switching from Cellular to WiFi in one time step.
*   **Screen Brightness**: Fixed brightness level (0.0 to 1.0).
*   **GPS State**: Whether the GPS module is active high-accuracy mode.

## Scenario 1: Library (沉浸阅读)
*   **Description**: Low intensity, stable environment.
*   **CPU**: $\alpha=2, \beta=18$ (Mean Load $\approx 0.1$)
*   **Network**: $p_{loss}=0.0, p_{recover}=1.0$ (Stable WiFi)
*   **Screen Brightness**: 0.3 (Low)
*   **GPS**: Off

## Scenario 2: Commute (动态通勤)
*   **Description**: Medium intensity, unstable network (e.g., subway/bus), video streaming.
*   **CPU**: $\alpha=5, \beta=15$ (Mean Load $\approx 0.25$)
*   **Network**: $p_{loss}=0.01, p_{recover}=0.05$ (Frequent switching)
*   **Screen Brightness**: 0.6 (Medium)
*   **GPS**: Off

## Scenario 3: Gaming (高压竞技)
*   **Description**: High intensity, stable network (indoor), high performance requirement.
*   **CPU**: $\alpha=8, \beta=2$ (Mean Load $\approx 0.8$)
*   **Network**: $p_{loss}=0.0, p_{recover}=1.0$ (Stable WiFi)
*   **Screen Brightness**: 0.7 (High)
*   **GPS**: Off

## Scenario 4: "The Influencer Commute" (移动户外直播)
*   **Description**: Very high intensity, outdoors, unstable network, GPS active.
*   **CPU**: $\alpha=4, \beta=2$ (Mean Load $\approx 0.67$, High Variance)
*   **Network**: $p_{loss}=0.02, p_{recover}=0.02$ (Very Unstable)
*   **Screen Brightness**: 1.0 (Max)
*   **GPS**: On
