! Copyright 2026 - The Minton Group at Purdue University
! This file is part of Swiftest.
! Swiftest is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License
! as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.
! Swiftest is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty
! of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
! You should have received a copy of the GNU General Public License along with Swiftest.
! If not, see: https://www.gnu.org/licenses.
submodule(swiftest) s_swiftest_extension
   !! The extension points of Swiftest, filled in by this fork for its one extension, the LIPAD add-on to SyMBA
   !! (src/lipad). A run switches LIPAD on with the parameter LIPAD = T and the SyMBA integrator, as it switches on
   !! Ringmoons with RINGMOONS = T, so that the two add-ons can ride on the same system. param%extension is then
   !! LIPAD_INTEGRATOR, the name the run reports. It owns the parameter LIPAD and those whose names start with LIPAD_,
   !! which it parses itself. It adds no integrator of its own.
   use lipad, only: lipad_util_construct_system, LIPAD_INTEGRATOR
   implicit none

   character(*), parameter :: LIPAD_SWITCH = "LIPAD"
      !! The parameter that switches the LIPAD add-on on

contains

   module function swiftest_extension_owns_param(param_name) result(lowns)
      !! author: David A. Minton
      !!
      !! The parameter LIPAD, which switches the add-on on, and those whose names start with LIPAD_ belong to the LIPAD
      !! add-on, which parses them itself (lipad_util_read_param).
      implicit none
      ! Arguments
      character(len=*), intent(in) :: param_name
         !! Name of a parameter that Swiftest itself does not recognize, in upper case
      ! Result
      logical                      :: lowns
         !! True if the parameter belongs to an extension, which reads it from ext_param_name and ext_param_value

      lowns = (index(param_name, "LIPAD_") == 1) .or. (trim(param_name) == LIPAD_SWITCH)

      return
   end function swiftest_extension_owns_param


   module function swiftest_extension_integrator(name, integrator, extension) result(lfound)
      !! author: David A. Minton
      !!
      !! This fork adds no integrator: LIPAD is an add-on to SyMBA, switched on by LIPAD = T.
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

      lfound = .false.

      return
   end function swiftest_extension_integrator


   module subroutine swiftest_extension_construct_system(nbody_system, param, lhandled)
      !! author: David A. Minton
      !!
      !! Builds the SyMBA system with LIPAD's bodies and the LIPAD add-on (lipad_util_construct_system) when the parameter
      !! file says LIPAD = T, which needs the SyMBA integrator. Other add-ons, such as Ringmoons, are appended after
      !! LIPAD's by swiftest_util_setup_construct_system.
      implicit none
      ! Arguments
      class(swiftest_nbody_system), allocatable, target, intent(inout) :: nbody_system
         !! Swiftest nbody system object, to be allocated by the extension
      class(swiftest_parameters),                intent(inout) :: param
         !! Current run configuration parameters
      logical,                                   intent(out)   :: lhandled
         !! True if the extension built the system, so the integrator's own constructor is skipped
      ! Internals
      integer(I4B) :: k
      logical :: lon

      ! The value of LIPAD in the parameter file, if it is there
      lon = .false.
      if (allocated(param%ext_param_name)) then
         do k = 1, size(param%ext_param_name)
            if (trim(adjustl(param%ext_param_name(k))) /= LIPAD_SWITCH) cycle
            select case(upper(param%ext_param_value(k)))
            case("T", "TRUE", ".TRUE.", "Y", "YES")
               lon = .true.
            case("F", "FALSE", ".FALSE.", "N", "NO")
               lon = .false.
            case default
               write(*,*) "Invalid value for LIPAD parameter LIPAD: ", trim(param%ext_param_value(k))
               call base_util_exit(FAILURE, param%display_unit)
            end select
         end do
      end if

      lhandled = lon
      if (.not. lon) return
      if (param%integrator /= INT_SYMBA) then
         write(*,*) "LIPAD requires the SyMBA integrator"
         call base_util_exit(FAILURE, param%display_unit)
      end if
      param%extension = LIPAD_INTEGRATOR
      call lipad_util_construct_system(nbody_system, param)

      return

   contains

      pure function upper(str) result(ustr)
         !! The string, adjusted left and trimmed, in upper case
         character(len=*), intent(in) :: str
         character(len=:), allocatable :: ustr
         integer(I4B) :: i, ic

         ustr = trim(adjustl(str))
         do i = 1, len(ustr)
            ic = iachar(ustr(i:i))
            if ((ic >= iachar("a")) .and. (ic <= iachar("z"))) ustr(i:i) = achar(ic - 32)
         end do
         return
      end function upper

   end subroutine swiftest_extension_construct_system

end submodule s_swiftest_extension
