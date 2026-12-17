! Copyright 2026 - The Minton Group at Purdue University
! This file is part of Swiftest.
! Swiftest is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License
! as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
! Swiftest is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty
! of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
! You should have received a copy of the GNU General Public License along with Swiftest.
! If not, see: https://www.gnu.org/licenses.
submodule(swiftest) s_swiftest_extension
   !! The extension points of Swiftest, filled in by this fork for its one extension, the SyMBA-LIPAD integrator
   !! (src/lipad). LIPAD runs as SyMBA: param%integrator is SyMBA, so that every check Swiftest makes of SyMBA applies to
   !! it, and param%extension is LIPAD_INTEGRATOR, which tells swiftest_extension_construct_system to build a LIPAD
   !! system. It owns the parameters whose names start with LIPAD_, which it parses itself.
   use lipad, only: lipad_util_construct_system, LIPAD_INTEGRATOR
   implicit none

contains

   module function swiftest_extension_owns_param(param_name) result(lowns)
      !! author: David A. Minton
      !!
      !! The parameters whose names start with LIPAD_ belong to the SyMBA-LIPAD integrator, which parses them itself
      !! (lipad_util_read_param).
      implicit none
      ! Arguments
      character(len=*), intent(in) :: param_name
         !! Name of a parameter that Swiftest itself does not recognize, in upper case
      ! Result
      logical                      :: lowns
         !! True if the parameter belongs to an extension, which reads it from ext_param_name and ext_param_value

      lowns = (index(param_name, "LIPAD_") == 1)

      return
   end function swiftest_extension_owns_param


   module function swiftest_extension_integrator(name, integrator, extension) result(lfound)
      !! author: David A. Minton
      !!
      !! Recognizes the name of the SyMBA-LIPAD integrator, LIPAD (or its own name, SyMBA-LIPAD), which runs as SyMBA.
      implicit none
      ! Arguments
      character(len=*),              intent(in)    :: name
         !! Integrator name given on the command line, in upper case
      character(len=:), allocatable, intent(inout) :: integrator
         !! The built-in integrator the extension's integrator runs as (one of the INT_ names), if it is found
      character(len=:), allocatable, intent(inout) :: extension
         !! The extension's own name for its integrator, as the run reports it, if it is found
      ! Result
      logical                                      :: lfound
         !! True if the name is the integrator of an extension

      select case(trim(adjustl(name)))
      case("LIPAD", "SYMBA-LIPAD", "SYMBA_LIPAD")
         integrator = INT_SYMBA
         extension = LIPAD_INTEGRATOR
         lfound = .true.
      case default
         lfound = .false.
      end select

      return
   end function swiftest_extension_integrator


   module subroutine swiftest_extension_construct_system(nbody_system, param, lhandled)
      !! author: David A. Minton
      !!
      !! Builds the SyMBA-LIPAD system when the run uses the LIPAD integrator (lipad_util_construct_system).
      implicit none
      ! Arguments
      class(swiftest_nbody_system), allocatable, target, intent(inout) :: nbody_system
         !! Swiftest nbody system object, to be allocated by the extension
      class(swiftest_parameters),                intent(inout) :: param
         !! Current run configuration parameters
      logical,                                   intent(out)   :: lhandled
         !! True if the extension built the system, so the integrator's own constructor is skipped

      lhandled = (param%extension == LIPAD_INTEGRATOR)
      if (lhandled) call lipad_util_construct_system(nbody_system, param)

      return
   end subroutine swiftest_extension_construct_system

end submodule s_swiftest_extension
