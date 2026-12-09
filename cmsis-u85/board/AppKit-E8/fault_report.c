/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Fault handlers that report instead of looping: the fault status registers
 * and the stacked exception frame (the faulting PC and LR) go to the console
 * (the DTCM log buffer console_log of retarget_stdio_log.c, which the debugger
 * reads), then the core
 * stops in a loop where the debugger finds it. The pack's vectors.c declares
 * these handlers weak, aliased to its silent Fault_Handler.
 */

#include <stdint.h>
#include <stdio.h>

#include "RTE_Components.h"
#include CMSIS_device_header

__attribute__((used)) void fault_report(const char *name, const uint32_t *frame, uint32_t exc_return)
{
    const uint32_t cfsr = SCB->CFSR, hfsr = SCB->HFSR, mmfar = SCB->MMFAR, bfar = SCB->BFAR;
    printf("\n*** %s: CFSR %08lx HFSR %08lx MMFAR %08lx BFAR %08lx EXC_RETURN %08lx\n", name, (unsigned long)cfsr,
           (unsigned long)hfsr, (unsigned long)mmfar, (unsigned long)bfar, (unsigned long)exc_return);
    if (frame != NULL) {
        printf("*** stacked r0 %08lx r1 %08lx r2 %08lx r3 %08lx r12 %08lx lr %08lx pc %08lx xpsr %08lx\n",
               (unsigned long)frame[0], (unsigned long)frame[1], (unsigned long)frame[2], (unsigned long)frame[3],
               (unsigned long)frame[4], (unsigned long)frame[5], (unsigned long)frame[6], (unsigned long)frame[7]);
    }
    if (cfsr & SCB_CFSR_BUSFAULTSR_Msk) {
        printf("*** BusFault:%s%s%s%s%s%s\n", (cfsr & SCB_CFSR_IBUSERR_Msk) ? " IBUSERR" : "",
               (cfsr & SCB_CFSR_PRECISERR_Msk) ? " PRECISERR" : "", (cfsr & SCB_CFSR_IMPRECISERR_Msk) ? " IMPRECISERR" : "",
               (cfsr & SCB_CFSR_UNSTKERR_Msk) ? " UNSTKERR" : "", (cfsr & SCB_CFSR_STKERR_Msk) ? " STKERR" : "",
               (cfsr & SCB_CFSR_BFARVALID_Msk) ? " BFARVALID" : "");
    }
    if (cfsr & SCB_CFSR_MEMFAULTSR_Msk) {
        printf("*** MemManage:%s%s%s%s%s\n", (cfsr & SCB_CFSR_IACCVIOL_Msk) ? " IACCVIOL" : "",
               (cfsr & SCB_CFSR_DACCVIOL_Msk) ? " DACCVIOL" : "", (cfsr & SCB_CFSR_MUNSTKERR_Msk) ? " MUNSTKERR" : "",
               (cfsr & SCB_CFSR_MSTKERR_Msk) ? " MSTKERR" : "", (cfsr & SCB_CFSR_MMARVALID_Msk) ? " MMARVALID" : "");
    }
    if (cfsr & SCB_CFSR_USGFAULTSR_Msk) {
        printf("*** UsageFault:%s%s%s%s%s%s\n", (cfsr & SCB_CFSR_UNDEFINSTR_Msk) ? " UNDEFINSTR" : "",
               (cfsr & SCB_CFSR_INVSTATE_Msk) ? " INVSTATE" : "", (cfsr & SCB_CFSR_INVPC_Msk) ? " INVPC" : "",
               (cfsr & SCB_CFSR_NOCP_Msk) ? " NOCP" : "", (cfsr & SCB_CFSR_UNALIGNED_Msk) ? " UNALIGNED" : "",
               (cfsr & SCB_CFSR_DIVBYZERO_Msk) ? " DIVBYZERO" : "");
    }
    if (hfsr & SCB_HFSR_FORCED_Msk) {
        printf("*** HardFault: FORCED (escalated)\n");
    }
    if (hfsr & SCB_HFSR_VECTTBL_Msk) {
        printf("*** HardFault: VECTTBL\n");
    }
    for (;;) {
        __NOP();
    }
}

/* The stacked frame: on the PSP or the MSP, by bit 2 of EXC_RETURN. */
#define FAULT_ENTRY(name)                                                            \
    __attribute__((naked)) void name##_Handler(void)                                 \
    {                                                                                \
        __asm volatile("tst lr, #4\n"                                                \
                       "ite eq\n"                                                    \
                       "mrseq r1, msp\n"                                              \
                       "mrsne r1, psp\n"                                              \
                       "mov r2, lr\n"                                                 \
                       "ldr r0, =fault_name_" #name "\n"                              \
                       "b fault_report\n");                                           \
    }                                                                                \
    const char fault_name_##name[] = #name;

FAULT_ENTRY(HardFault)
FAULT_ENTRY(BusFault)
FAULT_ENTRY(MemManage)
FAULT_ENTRY(UsageFault)
FAULT_ENTRY(SecureFault)
