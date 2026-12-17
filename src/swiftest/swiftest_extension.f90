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
   !! (src/lipad). LIPAD runs as SyMBA: its integrator name reads in as SyMBA, so that every check Swiftest makes of SyMBA
   !! applies to it, and it builds its own system in swiftest_extension_construct_system. It owns the parameters whose
   !! names start with LIPAD_, which it parses itself.
   use lipad, only: lipad_util_construct_system
   implicit none

   logical :: llipad = .false.
      !! .true. once the LIPAD integrator has been asked for, until the system is built. The name reads in as SyMBA, so
      !! this is what tells swiftest_extension_construct_system to build a LIPAD system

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


   module function swiftest_extension_integrator(name, integrator) result(lfound)
      !! author: David A. Minton
      !!
      !! Recognizes the name of the SyMBA-LIPAD integrator, LIPAD (or its Fortran name, SyMBA-LIPAD), which runs as SyMBA,
      !! and records that the system to be built is a LIPAD one.
      implicit none
      ! Arguments
      character(len=*),              intent(in)    :: name
         !! Integrator name given on the command line, in upper case
      character(len=:), allocatable, intent(inout) :: integrator
         !! The built-in integrator the extension's integrator runs as (one of the INT_ names), if it is found. It may be
         !! unallocated on entry (swiftest_io_get_args deallocates it before it reads the name)
      ! Result
      logical                                      :: lfound
         !! True if the name is the integrator of an extension

      select case(trim(adjustl(name)))
      case("LIPAD", "SYMBA-LIPAD", "SYMBA_LIPAD")
         integrator = INT_SYMBA
         llipad = .true.
         lfound = .true.
      case default
         lfound = .false.
      end select

      return
   end function swiftest_extension_integrator


   module subroutine swiftest_extension_construct_system(nbody_system, param, lhandled)
      !! author: David A. Minton
      !!
      !! Builds the SyMBA-LIPAD system when the LIPAD integrator was asked for (lipad_util_construct_system).
      implicit none
      ! Arguments
      class(swiftest_nbody_system), allocatable, target, intent(inout) :: nbody_system
         !! Swiftest nbody system object, to be allocated by the extension
      class(swiftest_parameters),                intent(inout) :: param
         !! Current run configuration parameters
      logical,                                   intent(out)   :: lhandled
         !! True if the extension built the system, so the integrator's own constructor is skipped

      lhandled = llipad .and. (param%integrator == INT_SYMBA)
      llipad = .false.
      if (lhandled) call lipad_util_construct_system(nbody_system, param)

      return
   end subroutine swiftest_extension_construct_system

end submodule s_swiftest_extension
