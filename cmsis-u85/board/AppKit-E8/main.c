/*---------------------------------------------------------------------------
 * Copyright (c) 2025-2026 Arm Limited (or its affiliates). All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the License); you may
 * not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an AS IS BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * AppKit-E8 (M55_HP) board bring-up for the face recognition. Derived from the
 * Ensemble pack's DevKit-e8 board layer main.c: the Secure Enclave link, the
 * clocks, the MIPI DPHY power for the panel and the camera, the USB PHY
 * power and clock for SDS, then the application in an RTX thread.
 *---------------------------------------------------------------------------*/

#include <stdio.h>
#include <string.h>

#include "RTE_Components.h"
#include CMSIS_device_header

#include "board_config.h"
#include "main.h"

#include "se_services_port.h"
#include "services_lib_api.h"
#include "board_display.h"
#ifdef RTE_CMSIS_RTOS2
#include "cmsis_os2.h"
#endif

/* VBAT power control bits for the MIPI DPHY, its PLL and the USB PHY (pack layer main.c) */
#define VBAT_PWR_CTRL_TX_DPHY_PWR_MASK        (1U <<  0) /* Mask off the power supply for MIPI TX DPHY */
#define VBAT_PWR_CTRL_TX_DPHY_ISO             (1U <<  1) /* Enable isolation for MIPI TX DPHY */
#define VBAT_PWR_CTRL_RX_DPHY_PWR_MASK        (1U <<  4) /* Mask off the power supply for MIPI RX DPHY */
#define VBAT_PWR_CTRL_RX_DPHY_ISO             (1U <<  5) /* Enable isolation for MIPI RX DPHY */
#define VBAT_PWR_CTRL_DPHY_PLL_PWR_MASK       (1U <<  8) /* Mask off the power supply for MIPI PLL */
#define VBAT_PWR_CTRL_DPHY_PLL_ISO            (1U <<  9) /* Enable isolation for MIPI PLL */
#define VBAT_PWR_CTRL_DPHY_VPH_1P8_PWR_BYP_EN (1U << 12) /* dphy vph 1p8 power bypass enable */
#define VBAT_PWR_CTRL_UPHY_PWR_MASK           (1U << 16) /* Mask off the power supply for UPHY */
#define VBAT_PWR_CTRL_UPHY_ISO                (1U << 17) /* Enable isolation for UPHY */

/*
  Power up the MIPI DPHY (the display's and the camera's physical layer), as
  the pack's DevKit-e8 layer does in its vbat_init().
*/
static void dphy_power_init(void)
{
    VBAT->PWR_CTRL &= ~(VBAT_PWR_CTRL_TX_DPHY_PWR_MASK | VBAT_PWR_CTRL_RX_DPHY_PWR_MASK |
                        VBAT_PWR_CTRL_DPHY_PLL_PWR_MASK | VBAT_PWR_CTRL_DPHY_VPH_1P8_PWR_BYP_EN);
    VBAT->PWR_CTRL &= ~(VBAT_PWR_CTRL_TX_DPHY_ISO | VBAT_PWR_CTRL_RX_DPHY_ISO | VBAT_PWR_CTRL_DPHY_PLL_ISO);
}

/*
  Power and clock the bulk SRAM (SRAM0 and SRAM1, 8 MB at 0x02000000) through
  the Secure Enclave. The SE powers SRAM0 at boot only when its boot table
  loads something there (the A32 stub of .alif/M55_HP_mram_cfg.json); with a
  table written by another project it stays off, and an unpowered bulk SRAM
  drops every write and reads zeros, without a bus fault. RTX then switched
  into the app thread on an all-zero initial frame (its stack is in SRAM0):
  UsageFault INVSTATE, 2026-11-09. The C library's zero-initialisation of
  RW_SRAM0 ran before main and was lost the same way, so it is repeated here.
  SRAM1 (UNINIT) needs no zeroing.
*/
extern uint32_t Image$$RW_SRAM0$$ZI$$Base;
extern uint32_t Image$$RW_SRAM0$$ZI$$Length;

static int32_t bulk_sram_power_init(void)
{
    uint32_t error_code = 0;
    /* The request sets the whole memory power state, the MRAM included: without
       POWER_MEM_MRAM_ENABLE the SE powers down the MRAM this code runs from
       (the core then hangs on its next fetch and the debug port goes with it). */
    if (SERVICES_power_memory_req(se_services_s_handle,
                                  POWER_MEM_SRAM_0_ENABLE | POWER_MEM_SRAM_1_ENABLE | POWER_MEM_MRAM_ENABLE,
                                  &error_code) != SERVICES_REQ_SUCCESS || error_code != 0) {
        return 1;
    }
    if (SERVICES_clocks_enable_clock(se_services_s_handle, CLKEN_SRAM0, true, &error_code) != SERVICES_REQ_SUCCESS ||
        error_code != 0) {
        return 2;
    }
    if (SERVICES_clocks_enable_clock(se_services_s_handle, CLKEN_SRAM1, true, &error_code) != SERVICES_REQ_SUCCESS ||
        error_code != 0) {
        return 3;
    }
    /* A word written must read back, or the SRAM is still off. */
    volatile uint32_t *probe = &Image$$RW_SRAM0$$ZI$$Base;
    probe[0] = 0xA5A55A5AU;
    __DSB();
    SCB_CleanInvalidateDCache_by_Addr((void *)probe, 32);
    if (probe[0] != 0xA5A55A5AU) {
        return 4;
    }
    memset(&Image$$RW_SRAM0$$ZI$$Base, 0, (size_t)&Image$$RW_SRAM0$$ZI$$Length);
    SCB_CleanDCache();
    return 0;
}

#ifdef RTE_SDS_IO_CLIENT_USB
/*
  The USB device (SDS over the MCU USB connector): its 20 MHz clock through
  the Secure Enclave and the USB PHY's power (VBAT), as the pack's AppKit-E8
  layer does in clock_init() and vbat_init(). Not the SE run-profile write
  that other Ensemble examples add for the PHY (SERVICES_set_run_cfg with
  USB_PHY_MASK): on the AppKit-E8 it changed more of the power state than the
  PHY gating, and the Ethos-U85's next job failed (2026-11-09).
*/
static int32_t usb_power_init(void)
{
    uint32_t error_code = 0;
    if (SERVICES_clocks_enable_clock(se_services_s_handle, CLKEN_CLK_20M, true, &error_code) != 0 || error_code != 0) {
        return 1;
    }
    VBAT->PWR_CTRL &= ~VBAT_PWR_CTRL_UPHY_PWR_MASK;
    VBAT->PWR_CTRL &= ~VBAT_PWR_CTRL_UPHY_ISO;
    return 0;
}
#endif

#ifdef RTE_CMSIS_RTOS2
#ifndef APP_THREAD_STACK_SIZE
#define APP_THREAD_STACK_SIZE 0x8000
#endif
static uint64_t app_thread_stack[APP_THREAD_STACK_SIZE / 8] __attribute__((section(".bss.ai_pool")));
static const osThreadAttr_t app_thread_attr = {
    .name       = "app",
    .stack_mem  = app_thread_stack,
    .stack_size = sizeof(app_thread_stack),
    .priority   = osPriorityNormal,
};

static void app_thread(void *argument)
{
    (void)argument;
    app_main();
    for (;;) {
        osDelay(osWaitForever);
    }
}
#endif

int main(void)
{
    /* Apply the Conductor pin configuration */
    board_pins_config();

    /* Apply the Conductor GPIO configuration */
    board_gpios_config();

    /* Bring up the Secure Enclave services (MHU link to the SE) */
    se_services_port_init();

    /* Request the clocks the SE has to enable for this core */
    board_clocks_config(CLKEN_HFOSC_MASK | CLKEN_CLK_100M_MASK);

    /* Initialize STDIO first (the console log buffer in the DTCM,
       retarget_stdio_log.c, no UART), so that a fault in the power-up steps
       below is reported (fault_report.c) */
    stdio_init();
    printf("AppKit-E8 face recognition: board bring-up\n");

    /* The bulk SRAM before anything lives there: the thread stacks, the
       ExecuTorch pools and the panel buffers */
    const int32_t sram_status = bulk_sram_power_init();
    printf("bulk SRAM: %s (%ld)\n", sram_status == 0 ? "powered" : "power request FAILED", (long)sram_status);

    /* Power up the MIPI DPHY before the display and camera drivers touch it */
    dphy_power_init();

#ifdef RTE_SDS_IO_CLIENT_USB
    /* The USB device (SDS over the MCU USB): its clock and the PHY's power */
    const int32_t usb_status = usb_power_init();
    printf("USB PHY: %s (%ld)\n", usb_status == 0 ? "powered" : "power-up FAILED", (long)usb_status);
#endif

    #if defined(ETHOSU_ARCH)
    /* Initialize Ethos NPU */
    ethos_setup();
    #endif

#ifdef RTE_CMSIS_RTOS2
    /* The application's threads and the SDS Stream component need
       CMSIS-RTOS2: run the application in an RTX thread. Its stack lives in
       the bulk SRAM next to the ExecuTorch pools. */
    osKernelInitialize();
    osThreadNew(app_thread, NULL, &app_thread_attr);
    osKernelStart();
    for (;;) {}
#else
    return app_main();
#endif
}
